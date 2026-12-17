#!/usr/bin/env bash
set -euo pipefail

# Self-contained microWakeWord v2 training pipeline for "Hey Skydive".
# Runs on a Linux x86_64 GPU box (e.g. CoreWeave RTX PRO 6000 Blackwell).
# Outputs:
#   /work/out/hey_skydive.tflite
#   /work/out/tflite_streaming_roc.txt
#   /work/out/training_parameters.yaml
#   /work/out/summary.json
#   /work/out/sample_pos_*.wav

export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
WORK="${WORK:-/work}"
OUT="$WORK/out"
mkdir -p "$WORK" "$OUT"
cd "$WORK"

log() {
  echo "[$(date -u '+%H:%M:%S')] $*"
}

NCPU="$(nproc)"
log "=== Host info ==="
uname -a
log "CPUs: $NCPU"
df -h "$WORK" /tmp
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || true

log "=== 1. System packages & uv ==="
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  build-essential curl git wget unzip tar ffmpeg libsndfile1 espeak-ng \
  python3 python3-dev python3-venv ca-certificates aria2 >/dev/null
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="$HOME/.local/bin:$PATH"
fi

log "=== 2. Check Python environments (separate TTS & microWakeWord venvs) ==="
if [ ! -d "$WORK/venv-tts" ]; then
  uv venv --python 3.12 "$WORK/venv-tts" >/dev/null
  # PyTorch with CUDA 12.8+ (supports Blackwell sm_120)
  uv pip install --python "$WORK/venv-tts/bin/python" --quiet \
    "torch" "torchaudio" --index-url https://download.pytorch.org/whl/cu128 || \
    uv pip install --python "$WORK/venv-tts/bin/python" --quiet "torch" "torchaudio"
  if [ ! -d "$WORK/piper-sample-generator" ]; then
    git clone --depth 1 https://github.com/rhasspy/piper-sample-generator "$WORK/piper-sample-generator" >/dev/null
  fi
  uv pip install --python "$WORK/venv-tts/bin/python" --quiet \
    "piper-tts==1.3.0" "numpy>=2,<3" "onnxruntime" "soundfile" "audiomentations==0.33.0" "webrtcvad-wheels"
fi

if [ ! -d "$WORK/venv-mww" ]; then
  uv venv --python 3.12 "$WORK/venv-mww" >/dev/null
  uv pip install --python "$WORK/venv-mww/bin/python" --quiet \
    setuptools wheel
  uv pip install --python "$WORK/venv-mww/bin/python" --quiet \
    "tensorflow[and-cuda]==2.22.0" \
    "tensorboard" \
    "h5py" \
    "ai-edge-litert" \
    "numpy>=2,<3" \
    "scipy" \
    "soundfile" \
    "librosa" \
    "pyarrow" \
    "datasets<4" \
    "audiomentations==0.41.0" \
    "mmap_ninja" \
    "pymicro-features>=2,<3" \
    "pyyaml" \
    "webrtcvad-wheels" \
    "tqdm" \
    "git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f"
  if [ ! -d "$WORK/microWakeWord" ]; then
    git clone --depth 1 https://github.com/kahrendt/microWakeWord "$WORK/microWakeWord" >/dev/null
  fi
  uv pip install --python "$WORK/venv-mww/bin/python" --quiet --no-deps -e "$WORK/microWakeWord"
fi

log "=== 3. Probe GPU acceleration & imports ==="
PYTHONPATH="$WORK/piper-sample-generator" "$WORK/venv-tts/bin/python" -c "
import torch
from piper_train.vits import commons
import piper_sample_generator.__main__
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    x = torch.randn(64, 64, device='cuda') @ torch.randn(64, 64, device='cuda')
    print('torch cuda matmul ok:', float(x.mean()))
print('piper imports ok')
"

"$WORK/venv-mww/bin/python" -c "
import os, tempfile, numpy as np, scipy.io.wavfile, tensorflow as tf
import audiomentations as A
assert hasattr(A, 'Lambda'), 'audiomentations missing Lambda'
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.clips import Clips
from microwakeword.audio.spectrograms import SpectrogramGeneration
import microwakeword.model_train_eval as mte
import microwakeword.mixednet as mixednet
from microwakeword import utils
from microwakeword.layers import modes
from ai_edge_litert.interpreter import Interpreter

with tempfile.TemporaryDirectory() as td:
    wdir = os.path.join(td, 'w'); bdir = os.path.join(td, 'b'); rdir = os.path.join(td, 'r')
    os.makedirs(wdir); os.makedirs(bdir); os.makedirs(rdir)
    scipy.io.wavfile.write(f'{wdir}/0.wav', 16000, np.zeros(16000, dtype=np.int16))
    scipy.io.wavfile.write(f'{bdir}/0.wav', 16000, np.random.randint(-1000, 1000, 48000, dtype=np.int16))
    rir = np.zeros(4000, dtype=np.int16); rir[0] = 32767
    scipy.io.wavfile.write(f'{rdir}/0.wav', 16000, rir)
    aug = Augmentation(augmentation_duration_s=3.2, impulse_paths=[rdir], background_paths=[bdir], min_jitter_s=0.195, max_jitter_s=0.205)
    clips = Clips(input_directory=wdir, file_pattern='*.wav', remove_silence=False, random_split_seed=None)
    sg = SpectrogramGeneration(clips=clips, augmenter=aug, slide_frames=2, step_ms=10)
    specs = list(sg.spectrogram_generator(split=None, repeat=1))
    assert len(specs) == 2 and specs[0].shape[1] == 40, f'bad spec shape: {len(specs)} {specs[0].shape}'
    w = tf.summary.create_file_writer(os.path.join(td, 'tb'))
    with w.as_default():
        tf.summary.scalar('smoke', 1.0, step=0)
        w.flush()
    m = tf.keras.Sequential([tf.keras.layers.Input((4,)), tf.keras.layers.Dense(1)])
    m.save_weights(os.path.join(td, 'w.weights.h5'))
print('smoke: Augmentation + SpectrogramGeneration + tensorboard + h5py OK', specs[0].shape)
"

TF_GPU_OK=1
"$WORK/venv-mww/bin/python" -c "
import tensorflow as tf
print('tf:', tf.__version__, 'gpus:', tf.config.list_physical_devices('GPU'))
with tf.device('/GPU:0'):
    x = tf.random.normal([4, 150, 40, 1])
    w = tf.random.normal([5, 3, 1, 16])
    y = tf.nn.conv2d(x, w, strides=1, padding='SAME')
    print('tf gpu conv2d ok:', float(tf.reduce_mean(y)))
" || TF_GPU_OK=0
log "TF_GPU_OK=$TF_GPU_OK"

log "=== 4. Download Piper models + augmentation audio + precomputed negatives in parallel ==="
mkdir -p "$WORK/tts_models" "$WORK/negative_datasets" "$WORK/esc50" "$WORK/fma"

dl() {
  local url="$1" dest="$2"
  if [ ! -s "$dest" ]; then
    rm -f "$dest" "$dest.aria2"
    aria2c -x 8 -s 8 -k 4M --file-allocation=none --summary-interval=0 --console-log-level=error --show-console-readout=false \
      -d "$(dirname "$dest")" -o "$(basename "$dest")" "$url" \
      || wget -q -O "$dest" "$url"
    if [ ! -s "$dest" ]; then
      echo "ERROR: failed to download $url" >&2
      return 1
    fi
  fi
}

cp "$WORK/piper-sample-generator/models/en_US-libritts_r-medium.pt.json" "$WORK/tts_models/en_US-libritts_r-medium.pt.json"
pids=()
dl "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt" "$WORK/tts_models/en_US-libritts_r-medium.pt" & pids+=($!)
dl "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx?download=true" "$WORK/tts_models/en_GB-vctk-medium.onnx" & pids+=($!)
dl "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx.json?download=true" "$WORK/tts_models/en_GB-vctk-medium.onnx.json" & pids+=($!)
dl "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/arctic/medium/en_US-arctic-medium.onnx?download=true" "$WORK/tts_models/en_US-arctic-medium.onnx" & pids+=($!)
dl "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/arctic/medium/en_US-arctic-medium.onnx.json?download=true" "$WORK/tts_models/en_US-arctic-medium.onnx.json" & pids+=($!)

HF_MWW="https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main"
dl "$HF_MWW/dinner_party_eval.zip" "$WORK/negative_datasets/dinner_party_eval.zip" & pids+=($!)
dl "$HF_MWW/dinner_party.zip" "$WORK/negative_datasets/dinner_party.zip" & pids+=($!)
dl "$HF_MWW/no_speech.zip" "$WORK/negative_datasets/no_speech.zip" & pids+=($!)
dl "$HF_MWW/speech.zip" "$WORK/negative_datasets/speech.zip" & pids+=($!)

# Background noise datasets for augmentation (ESC-50 environmental sounds + FMA music)
dl "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip" "$WORK/esc50/esc50.zip" & pids+=($!)
dl "https://huggingface.co/datasets/mchl914/fma_xsmall/resolve/main/fma_xs.zip" "$WORK/fma/fma_xs.zip" & pids+=($!)

for p in "${pids[@]}"; do
  wait "$p"
done
log "Downloads complete."

log "=== 5. Extract negative datasets & prepare 16kHz augmentation audio ==="
upids=()
for z in dinner_party_eval dinner_party no_speech speech; do
  if [ ! -d "$WORK/negative_datasets/$z" ]; then
    (unzip -q "$WORK/negative_datasets/$z.zip" -d "$WORK/negative_datasets" && rm -f "$WORK/negative_datasets/$z.zip") & upids+=($!)
  fi
done

if [ ! -d "$WORK/esc50_16k" ]; then
  (
    mkdir -p "$WORK/esc50_16k"
    unzip -q "$WORK/esc50/esc50.zip" -d "$WORK/esc50"
    find "$WORK/esc50" -path '*/audio/*.wav' | xargs -P "$NCPU" -I{} bash -c '
      f="$1"; b="$(basename "$f")"
      ffmpeg -nostdin -loglevel error -y -i "$f" -ar 16000 -ac 1 -sample_fmt s16 "'"$WORK"'/esc50_16k/${b}"
    ' _ {}
    rm -rf "$WORK/esc50"
  ) & upids+=($!)
fi

if [ ! -d "$WORK/fma_16k" ]; then
  (
    mkdir -p "$WORK/fma_16k"
    unzip -q "$WORK/fma/fma_xs.zip" -d "$WORK/fma"
    find "$WORK/fma" -name '*.mp3' | xargs -P "$NCPU" -I{} bash -c '
      f="$1"; b="$(basename "$f" .mp3)"
      ffmpeg -nostdin -loglevel error -y -i "$f" -ar 16000 -ac 1 -sample_fmt s16 "'"$WORK"'/fma_16k/${b}.wav"
    ' _ {}
    rm -rf "$WORK/fma"
  ) & upids+=($!)
fi

if [ ! -d "$WORK/mit_rirs" ]; then
  (
    mkdir -p "$WORK/mit_rirs"
    "$WORK/venv-mww/bin/python" -c "
import datasets, scipy.io.wavfile, numpy as np
ds = datasets.load_dataset('davidscripka/MIT_environmental_impulse_responses', split='train')
for i, row in enumerate(ds):
    arr = np.clip(row['audio']['array'] * 32767.0, -32768, 32767).astype(np.int16)
    scipy.io.wavfile.write(f'$WORK/mit_rirs/rir_{i:04d}.wav', 16000, arr)
print('mit_rirs count:', len(ds))
"
  ) & upids+=($!)
fi

for p in "${upids[@]}"; do
  wait "$p"
done
ls -la "$WORK/negative_datasets"
log "esc50_16k count: $(ls "$WORK/esc50_16k" | wc -l)"
log "fma_16k count: $(ls "$WORK/fma_16k" | wc -l)"
log "mit_rirs count: $(ls "$WORK/mit_rirs" | wc -l)"

log "=== 6. Generate synthetic TTS positive & hard-negative samples ==="
"$WORK/venv-tts/bin/python" - <<'PY'
import os, subprocess, sys, shutil
from pathlib import Path

WORK = Path(os.environ.get("WORK", "/work"))
PY_BIN = str(WORK / "venv-tts/bin/python")
LIBRI = str(WORK / "tts_models/en_US-libritts_r-medium.pt")
VCTK = str(WORK / "tts_models/en_GB-vctk-medium.onnx")
ARCTIC = str(WORK / "tts_models/en_US-arctic-medium.onnx")

def run_gen(text, out_dir, count, model, batch_size=256, max_speakers=None, extra=None):
    out_dir = Path(out_dir)
    if out_dir.exists() and len(list(out_dir.glob("*.wav"))) >= count:
        print(f"skip {out_dir} (already has {count})")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY_BIN, "-m", "piper_sample_generator", text,
        "--model", model,
        "--max-samples", str(count),
        "--output-dir", str(out_dir),
        "--length-scales", "0.75", "0.85", "0.92", "1.0", "1.08", "1.18", "1.30",
        "--noise-scales", "0.333", "0.5", "0.667", "0.8", "0.95",
        "--noise-scale-ws", "0.6", "0.8", "1.0",
    ]
    if model.endswith(".pt"):
        cmd += ["--batch-size", str(batch_size), "--slerp-weights", "0.0", "0.25", "0.5", "0.75", "1.0"]
    if max_speakers is not None:
        cmd += ["--max-speakers", str(max_speakers)]
    if extra:
        cmd += extra
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORK / "piper-sample-generator")
    env["OMP_NUM_THREADS"] = "2"
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        print(f"ERROR in {out_dir} (rc={res.returncode}):\n" + "\n".join(res.stdout.splitlines()[-40:]), flush=True)
        res.check_returncode()

# Positives (26,000 total) — single .pt load via phrase file, CPU .onnx jobs in parallel
from concurrent.futures import ThreadPoolExecutor

pos_txt = WORK / "pos_libri.txt"
pos_txt.write_text(
    "\n".join(["hey skydive."] * 12 + ["hey sky dive."] * 5 + ["hey, skydive."] * 3) + "\n"
)

onnx_pos_jobs = [
    ("hey skydive.", WORK / "pos_raw/vctk_1a", 1250, VCTK, 1, None),
    ("hey skydive.", WORK / "pos_raw/vctk_1b", 1250, VCTK, 1, None),
    ("hey sky dive.", WORK / "pos_raw/vctk_2", 1500, VCTK, 1, None),
    ("hey skydive.", WORK / "pos_raw/arctic_1", 1200, ARCTIC, 1, None),
    ("hey sky dive.", WORK / "pos_raw/arctic_2", 800, ARCTIC, 1, None),
]

def run_onnx(job):
    text, d, n, m, bs, ms = job
    print(f"[POS-ONNX] {text!r} x{n} ({Path(m).name})", flush=True)
    run_gen(text, d, n, m, batch_size=bs, max_speakers=ms)

with ThreadPoolExecutor(max_workers=5) as ex:
    futs = [ex.submit(run_onnx, j) for j in onnx_pos_jobs]
    print("[POS] pos_libri.txt x20000 (en_US-libritts_r-medium.pt, bs=512)", flush=True)
    run_gen(str(pos_txt), WORK / "pos_raw/libri", 20000, LIBRI, batch_size=512, max_speakers=900)

    # Adversarial / hard negatives (12,000 total across 40 phrases in ONE .pt load!)
    neg_phrases = [
        "skydive.", "sky dive.", "skydiver.", "skydiving.",
        "hey sky.", "hey skype.", "hey siri.", "hey dive.",
        "hey diver.", "high dive.", "high five.", "sky drive.",
        "hey sky drive.", "hey skydiver.", "hey skydiving.",
        "hey guy.", "hey guys.", "hey side.", "hey guide.",
        "hey five.", "hey live.", "hey vibe.", "hey wide.",
        "hey ride.", "hey slide.", "hey style.", "hey spider.",
        "hey tyler.", "hey kyle.", "hey driver.", "hey codex.",
        "hey claude.", "hey chat.", "hey deep dive.", "deep dive.",
        "free dive.", "night dive.", "day drive.", "stay alive.",
        "say hi.",
    ]
    neg_txt = WORK / "neg_phrases.txt"
    neg_txt.write_text("\n".join(neg_phrases) + "\n")
    print(f"[NEG] neg_phrases.txt ({len(neg_phrases)} phrases) x12000 (bs=512)", flush=True)
    run_gen(str(neg_txt), WORK / "neg_raw/all", 12000, LIBRI, batch_size=512, max_speakers=900)

    for f in futs:
        f.result()

# Copy a few sample WAVs for human/sanity inspection
out_samples = WORK / "out"
for idx, src in enumerate([
    WORK / "pos_raw/libri/0.wav",
    WORK / "pos_raw/libri/12.wav",
    WORK / "pos_raw/vctk_1a/0.wav",
    WORK / "pos_raw/arctic_1/0.wav",
]):
    if src.exists():
        shutil.copy2(src, out_samples / f"sample_pos_{idx}.wav")

print("Total pos wavs:", sum(1 for _ in (WORK / "pos_raw").rglob("*.wav")))
print("Total neg wavs:", sum(1 for _ in (WORK / "neg_raw").rglob("*.wav")))
PY

log "=== 7. Generate augmented spectrogram mmaps (parallel, CPU-only) ==="
CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2 "$WORK/venv-mww/bin/python" - <<'PY'
import os, random, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from mmap_ninja.ragged import RaggedMmap

WORK = Path(os.environ.get("WORK", "/work"))
NCPU = min(12, os.cpu_count() or 4)

def build_shard(args):
    shard_id, files, out_dir, repeat, slide_frames, seed, is_positive = args
    from microwakeword.audio.augmentation import Augmentation
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration
    random.seed(seed)
    np.random.seed(seed)

    augmenter = Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.15,
            "TanhDistortion": 0.1,
            "PitchShift": 0.15,
            "BandStopFilter": 0.1,
            "AddColorNoise": 0.15,
            "AddBackgroundNoise": 0.75,
            "Gain": 1.0,
            "RIR": 0.5,
        },
        impulse_paths=[str(WORK / "mit_rirs")],
        background_paths=[str(WORK / "fma_16k"), str(WORK / "esc50_16k")],
        background_min_snr_db=-3 if is_positive else -5,
        background_max_snr_db=15,
        min_jitter_s=0.195,
        max_jitter_s=0.205,
    )

    # Use microWakeWord's exact SpectrogramGeneration helper over a temp symlink dir
    tmp_dir = Path(out_dir).parent / f"_tmp_shard_{shard_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        os.symlink(f, tmp_dir / f"{i:06d}.wav")

    clips = Clips(
        input_directory=str(tmp_dir),
        file_pattern="*.wav",
        max_clip_duration_s=None,
        remove_silence=False,
        random_split_seed=None,
    )
    specs = SpectrogramGeneration(
        clips=clips,
        augmenter=augmenter,
        slide_frames=slide_frames,
        step_ms=10,
    )
    RaggedMmap.from_generator(
        out_dir=str(out_dir),
        sample_generator=specs.spectrogram_generator(split=None, repeat=repeat),
        batch_size=200,
        verbose=False,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return shard_id, len(files) * repeat

def process_group(name, raw_root, out_root, train_repeat, is_positive):
    all_files = sorted(str(p) for p in Path(raw_root).rglob("*.wav"))
    rng = random.Random(42 if is_positive else 1337)
    rng.shuffle(all_files)
    n = len(all_files)
    n_val = max(200, int(n * 0.10))
    n_test = max(200, int(n * 0.10))
    splits = {
        "validation": (all_files[:n_val], 1, 10),
        "testing": (all_files[n_val:n_val + n_test], 1, 1),
        "training": (all_files[n_val + n_test:], train_repeat, 10),
    }
    for split, (files, rep, slide) in splits.items():
        split_dir = Path(out_root) / split
        if split_dir.exists() and any(split_dir.glob("*_mmap")):
            print(f"skip {name}/{split}")
            continue
        split_dir.mkdir(parents=True, exist_ok=True)
        n_shards = NCPU if split == "training" else min(4, NCPU)
        chunks = [files[i::n_shards] for i in range(n_shards) if files[i::n_shards]]
        tasks = [
            (idx, chunk, str(split_dir / f"shard_{idx:02d}_mmap"), rep, slide, 1000 * (idx + 1) + hash((name, split)) % 997, is_positive)
            for idx, chunk in enumerate(chunks)
        ]
        print(f"[{name}/{split}] {len(files)} files x rep={rep}, slide={slide}, shards={len(tasks)}", flush=True)
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for sid, cnt in ex.map(build_shard, tasks):
                pass
        print(f"[{name}/{split}] done", flush=True)

process_group("positive", WORK / "pos_raw", WORK / "pos_features", train_repeat=2, is_positive=True)
process_group("hard_negative", WORK / "neg_raw", WORK / "neg_features", train_repeat=1, is_positive=False)
PY

# Verify negative_datasets layout and free raw wavs to keep disk roomy
rm -rf "$WORK/pos_raw" "$WORK/neg_raw" "$WORK/esc50_16k" "$WORK/fma_16k" "$WORK/mit_rirs"
df -h "$WORK"

log "=== 8. Write training_parameters.yaml ==="
cat > "$WORK/training_parameters.yaml" <<'YAML'
window_step_ms: 10
train_dir: /work/trained_models/hey_skydive
clip_duration_ms: 1500
eval_step_interval: 1000
batch_size: 128

training_steps:
  - 12000
  - 8000
  - 5000
learning_rates:
  - 0.001
  - 0.0005
  - 0.0002
positive_class_weight:
  - 1
  - 1
  - 1
negative_class_weight:
  - 20
  - 25
  - 30

time_mask_max_size:
  - 5
  - 5
  - 3
time_mask_count:
  - 2
  - 2
  - 1
freq_mask_max_size:
  - 5
  - 5
  - 3
freq_mask_count:
  - 2
  - 2
  - 1

minimization_metric: null
target_minimization: 0.9
maximization_metric: average_viable_recall

features:
  - features_dir: /work/pos_features
    sampling_weight: 2.0
    penalty_weight: 1.0
    truth: true
    truncation_strategy: truncate_start
    type: mmap
  - features_dir: /work/neg_features
    sampling_weight: 4.0
    penalty_weight: 1.5
    truth: false
    truncation_strategy: truncate_start
    type: mmap
  - features_dir: /work/negative_datasets/speech
    sampling_weight: 10.0
    penalty_weight: 1.0
    truth: false
    truncation_strategy: random
    type: mmap
  - features_dir: /work/negative_datasets/dinner_party
    sampling_weight: 10.0
    penalty_weight: 1.0
    truth: false
    truncation_strategy: random
    type: mmap
  - features_dir: /work/negative_datasets/no_speech
    sampling_weight: 5.0
    penalty_weight: 1.0
    truth: false
    truncation_strategy: random
    type: mmap
  - features_dir: /work/negative_datasets/dinner_party_eval
    sampling_weight: 0.0
    penalty_weight: 1.0
    truth: false
    truncation_strategy: split
    type: mmap
YAML
cp "$WORK/training_parameters.yaml" "$OUT/training_parameters.yaml"

log "=== 9. Train MixedNet (25k steps) + export quantized streaming TFLite ==="
if [ "$TF_GPU_OK" -eq 0 ]; then
  log "WARNING: TensorFlow GPU probe failed; falling back to CPU ($NCPU cores)."
  export CUDA_VISIBLE_DEVICES=""
fi
export TF_CPP_MIN_LOG_LEVEL=2

"$WORK/venv-mww/bin/python" -m microwakeword.model_train_eval \
  --training_config="$WORK/training_parameters.yaml" \
  --train 1 \
  --restore_checkpoint 1 \
  --test_tf_nonstreaming 0 \
  --test_tflite_nonstreaming 0 \
  --test_tflite_nonstreaming_quantized 0 \
  --test_tflite_streaming 0 \
  --test_tflite_streaming_quantized 1 \
  --use_weights "best_weights" \
  mixednet \
  --pointwise_filters "64,64,64,64" \
  --repeat_in_block "1, 1, 1, 1" \
  --mixconv_kernel_sizes '[5], [7,11], [9,15], [23]' \
  --residual_connection "0,0,0,0" \
  --first_conv_filters 32 \
  --first_conv_kernel_size 5 \
  --stride 3

log "=== 10. Collect artifacts ==="
QUANT_DIR="$WORK/trained_models/hey_skydive/tflite_stream_state_internal_quant"
cp "$QUANT_DIR/stream_state_internal_quant.tflite" "$OUT/hey_skydive.tflite"
if [ -f "$QUANT_DIR/tflite_streaming_roc.txt" ]; then
  cp "$QUANT_DIR/tflite_streaming_roc.txt" "$OUT/tflite_streaming_roc.txt"
fi

# Also emit non-streaming/best weights metadata & model size
"$WORK/venv-mww/bin/python" - <<'PY'
import json, os, time
from pathlib import Path
out = Path("/work/out")
tflite = out / "hey_skydive.tflite"
roc = out / "tflite_streaming_roc.txt"
summary = {
    "model_file": "hey_skydive.tflite",
    "model_bytes": tflite.stat().st_size,
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "has_roc": roc.exists(),
}
if roc.exists():
    lines = roc.read_text().splitlines()
    print("=== ROC TABLE (first 40 lines) ===")
    for ln in lines[:40]:
        print(ln)
    summary["roc_lines"] = len(lines)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("DONE:", summary)
PY

import AVFoundation
import AppKit
import SwiftUI
import WakeDiveCore

@MainActor
private final class ClipAudioPlayer: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published private(set) var playingKey: String? = nil
    var onPlayingChanged: ((Bool) -> Void)?
    private var player: AVAudioPlayer?

    func toggle(key: String, wavData: Data) -> String? {
        if playingKey == key {
            stop()
            return nil
        }
        stop()
        do {
            let p = try AVAudioPlayer(data: wavData)
            p.delegate = self
            guard p.prepareToPlay(), p.play() else {
                return "Could not start audio playback."
            }
            player = p
            playingKey = key
            onPlayingChanged?(true)
            return nil
        } catch {
            return "Playback failed: \(error.localizedDescription)"
        }
    }

    func toggle(key: String, url: URL) -> String? {
        if playingKey == key {
            stop()
            return nil
        }
        do {
            let data = try Data(contentsOf: url)
            return toggle(key: key, wavData: data)
        } catch {
            return "Could not read clip: \(error.localizedDescription)"
        }
    }

    func stop() {
        let wasPlaying = playingKey != nil
        player?.stop()
        player = nil
        playingKey = nil
        if wasPlaying {
            onPlayingChanged?(false)
        }
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor [weak self] in
            self?.stop()
        }
    }

    nonisolated func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: Error?) {
        Task { @MainActor [weak self] in
            self?.stop()
        }
    }
}

@MainActor
private final class FalsePositiveViewModel: ObservableObject {
    @Published var selectedEventID: String? = nil // nil => manual note
    @Published var selectedCategory: FalsePositiveCategory? = nil
    @Published var note: String = ""
    @Published var saveAudio: Bool = true
    @Published var reports: [FalsePositiveReport] = []
    @Published var statusMessage: String = ""
    @Published var statusIsError: Bool = false
    @Published var copiedSummary: Bool = false

    let player = ClipAudioPlayer()
    private weak var controller: WakeDiveController?
    private var copyResetTask: Task<Void, Never>?

    func attach(to controller: WakeDiveController, preselectEventID: String?) {
        self.controller = controller
        player.onPlayingChanged = { [weak controller] active in
            controller?.setClipPlaybackMuted(active)
        }
        reloadReports()
        statusMessage = ""
        statusIsError = false
        if let wanted = preselectEventID, controller.recentWakes.contains(where: { $0.id == wanted }) {
            selectedEventID = wanted
        } else if let latest = controller.recentWakes.first(where: { !controller.flaggedWakeIDs.contains($0.id) }) {
            selectedEventID = latest.id
        } else {
            selectedEventID = nil
        }
    }

    func detach() {
        copyResetTask?.cancel()
        copyResetTask = nil
        player.stop()
        player.onPlayingChanged = nil
    }

    func reloadReports() {
        guard let controller else { return }
        reports = controller.loadFalsePositives()
    }

    func selectedEvent(in controller: WakeDiveController) -> RecentWakeEvent? {
        guard let id = selectedEventID else { return nil }
        return controller.recentWakes.first(where: { $0.id == id })
    }

    func canSave(in controller: WakeDiveController) -> Bool {
        if selectedEvent(in: controller) != nil { return true }
        return !note.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || selectedCategory != nil
    }

    func save(in controller: WakeDiveController) {
        let ev = selectedEvent(in: controller)
        guard canSave(in: controller) else { return }
        do {
            let report = try controller.saveFalsePositive(
                event: ev,
                category: selectedCategory,
                note: note,
                saveAudio: saveAudio && (ev?.pcm16.isEmpty == false)
            )
            reloadReports()
            note = ""
            selectedCategory = nil
            statusIsError = false
            if let dur = report.audioDurationSeconds {
                statusMessage = String(format: "Saved false positive with %.1fs audio clip.", dur)
            } else {
                statusMessage = "Saved false positive."
            }
            // Move selection to the next unflagged recent wake, or manual mode if none remain.
            selectedEventID = controller.recentWakes.first(where: { !controller.flaggedWakeIDs.contains($0.id) })?.id
        } catch {
            statusIsError = true
            statusMessage = error.localizedDescription
        }
    }

    func delete(_ report: FalsePositiveReport, in controller: WakeDiveController) {
        if player.playingKey == "saved:\(report.id)" {
            player.stop()
        }
        do {
            try controller.deleteFalsePositive(id: report.id)
            reloadReports()
            statusIsError = false
            statusMessage = "Deleted report."
        } catch {
            statusIsError = true
            statusMessage = error.localizedDescription
        }
    }

    func togglePlayRecent(_ event: RecentWakeEvent) {
        guard !event.pcm16.isEmpty else { return }
        let wav = FalsePositiveStore.encodeWAV(pcm16: event.pcm16, sampleRate: 16_000)
        if let err = player.toggle(key: "recent:\(event.id)", wavData: wav) {
            statusIsError = true
            statusMessage = err
        }
    }

    func togglePlaySaved(_ report: FalsePositiveReport, in controller: WakeDiveController) {
        guard let url = controller.falsePositiveStore.audioURL(for: report) else { return }
        if let err = player.toggle(key: "saved:\(report.id)", url: url) {
            statusIsError = true
            statusMessage = err
        }
    }

    func openFolder(in controller: WakeDiveController) {
        let dir = controller.falsePositiveStore.directory
        if !FileManager.default.fileExists(atPath: dir.path) {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        }
        NSWorkspace.shared.open(dir)
    }

    func copySummary() {
        let text = FalsePositiveStore.formatSummaryMarkdown(reports)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        copiedSummary = true
        copyResetTask?.cancel()
        copyResetTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            guard let self, !Task.isCancelled else { return }
            self.copiedSummary = false
        }
    }
}

/// Floating window for inspecting, playing back, annotating, and saving false positives locally.
/// Zero timers or disk writes while closed.
@MainActor
final class FalsePositiveWindowController: NSObject, NSWindowDelegate {
    static let shared = FalsePositiveWindowController()

    private var panel: NSPanel?
    private var viewModel: FalsePositiveViewModel?

    func show(controller: WakeDiveController, preselectEventID: String? = nil) {
        if let panel, let vm = viewModel {
            vm.attach(to: controller, preselectEventID: preselectEventID)
            panel.orderFrontRegardless()
            NSApp.activate(ignoringOtherApps: true)
            panel.makeKey()
            return
        }

        let vm = FalsePositiveViewModel()
        vm.attach(to: controller, preselectEventID: preselectEventID)
        self.viewModel = vm

        let view = FalsePositiveView(
            controller: controller,
            vm: vm,
            player: vm.player,
            dismiss: { [weak self] in self?.close() }
        )
        let hosting = NSHostingController(rootView: view)
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 410, height: 520),
            styleMask: [.titled, .closable, .utilityWindow, .resizable],
            backing: .buffered,
            defer: false
        )
        p.title = "False Positives"
        p.minSize = NSSize(width: 380, height: 420)
        p.isFloatingPanel = true
        p.level = .floating
        p.hidesOnDeactivate = false
        p.isMovableByWindowBackground = true
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        p.contentViewController = hosting
        p.delegate = self
        p.center()
        self.panel = p

        p.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        p.makeKey()
    }

    func close() {
        viewModel?.detach()
        panel?.orderOut(nil)
    }

    func windowWillClose(_ notification: Notification) {
        viewModel?.detach()
    }
}

private struct FalsePositiveView: View {
    @ObservedObject var controller: WakeDiveController
    @ObservedObject var vm: FalsePositiveViewModel
    @ObservedObject var player: ClipAudioPlayer
    let dismiss: () -> Void

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.timeStyle = .medium
        f.dateStyle = .none
        return f
    }()

    private static let savedFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateStyle = .short
        f.timeStyle = .short
        return f
    }()

    private let chipColumns = [GridItem(.adaptive(minimum: 84), spacing: 6)]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Image(systemName: "flag.fill")
                    .font(.title3)
                    .foregroundStyle(.orange)
                    .frame(width: 24)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Log a False Positive")
                        .font(.headline)
                    Text("Saved strictly on this Mac. Nothing is uploaded.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }

            captureForm
            Divider()
            savedSection
            Divider()
            footer
        }
        .padding(14)
        .frame(minWidth: 380, minHeight: 420)
    }

    private var captureForm: some View {
        let selected = vm.selectedEvent(in: controller)
        return VStack(alignment: .leading, spacing: 8) {
            if !controller.recentWakes.isEmpty {
                HStack {
                    Text("Trigger")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("", selection: $vm.selectedEventID) {
                        ForEach(controller.recentWakes) { ev in
                            let flagged = controller.flaggedWakeIDs.contains(ev.id) ? " (saved)" : ""
                            Text("\(Self.timeFormatter.string(from: ev.timestamp)) · wake \(String(format: "%.3f", ev.stage1Score))\(flagged)")
                                .tag(Optional(ev.id))
                        }
                        Divider()
                        Text("Manual note (no clip)").tag(Optional<String>.none)
                    }
                    .labelsHidden()
                    .controlSize(.small)
                }
            }

            if let ev = selected {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(alignment: .center, spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(eventMetricsLine(ev))
                                .font(.caption.monospacedDigit())
                            if let detail = eventDetailLine(ev) {
                                Text(detail)
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(2)
                            }
                        }
                        Spacer()
                        if !ev.pcm16.isEmpty {
                            let isPlaying = player.playingKey == "recent:\(ev.id)"
                            Button {
                                vm.togglePlayRecent(ev)
                            } label: {
                                Label(
                                    isPlaying ? "Stop" : String(format: "Play %.1fs", ev.durationSeconds),
                                    systemImage: isPlaying ? "stop.fill" : "play.fill"
                                )
                            }
                            .controlSize(.small)
                        }
                    }
                    if let hint = ev.tuningHint {
                        HStack(spacing: 4) {
                            Image(systemName: "lightbulb.fill")
                                .foregroundStyle(.orange)
                            Text(hint)
                        }
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(8)
                .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            } else {
                Text("No recent wake clip in memory. Add a manual note for what triggered it.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            LazyVGrid(columns: chipColumns, alignment: .leading, spacing: 6) {
                ForEach(FalsePositiveCategory.allCases) { cat in
                    let active = vm.selectedCategory == cat
                    Button(cat.rawValue) {
                        vm.selectedCategory = active ? nil : cat
                    }
                    .buttonStyle(.bordered)
                    .tint(active ? .accentColor : .secondary)
                    .controlSize(.mini)
                }
            }

            TextField("What did you say or what triggered it?", text: $vm.note)
                .textFieldStyle(.roundedBorder)
                .controlSize(.small)
                .onSubmit { vm.save(in: controller) }

            HStack(spacing: 8) {
                if let ev = selected, !ev.pcm16.isEmpty {
                    Toggle(String(format: "Save %.1fs WAV clip", ev.durationSeconds), isOn: $vm.saveAudio)
                        .font(.caption)
                        .controlSize(.small)
                }
                Spacer()
                Button {
                    vm.save(in: controller)
                } label: {
                    let alreadyFlagged = selected.map { controller.flaggedWakeIDs.contains($0.id) } ?? false
                    Text(alreadyFlagged ? "Update Report" : "Save False Positive")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(!vm.canSave(in: controller))
            }

            if !vm.statusMessage.isEmpty {
                Text(vm.statusMessage)
                    .font(.caption2)
                    .foregroundStyle(vm.statusIsError ? .orange : .green)
            }
        }
    }

    private var savedSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Saved (\(vm.reports.count))")
                    .font(.subheadline.weight(.medium))
                Spacer()
                Text("reports.jsonl · 0600")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }

            if vm.reports.isEmpty {
                VStack {
                    Text("No false positives saved yet. Only clips you save here are written to disk.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.vertical, 20)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 6) {
                        ForEach(vm.reports) { report in
                            savedRow(report)
                        }
                    }
                    .padding(.vertical, 2)
                }
                .frame(maxHeight: .infinity)
            }
        }
    }

    private func savedRow(_ report: FalsePositiveReport) -> some View {
        let hasAudio = controller.falsePositiveStore.audioURL(for: report) != nil
        let isPlaying = player.playingKey == "saved:\(report.id)"
        return HStack(alignment: .top, spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(Self.savedFormatter.string(from: report.timestamp))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                    if let cat = report.category {
                        Text(cat.rawValue)
                            .font(.caption2.weight(.medium))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Color.orange.opacity(0.14), in: Capsule())
                    }
                }
                Text(reportMetricsLine(report))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                if !report.note.isEmpty {
                    Text(report.note)
                        .font(.caption)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 4)
            HStack(spacing: 4) {
                if hasAudio {
                    Button {
                        vm.togglePlaySaved(report, in: controller)
                    } label: {
                        Image(systemName: isPlaying ? "stop.fill" : "play.fill")
                    }
                    .buttonStyle(.borderless)
                    .help(isPlaying ? "Stop clip" : "Play saved clip")
                }
                Button {
                    vm.delete(report, in: controller)
                } label: {
                    Image(systemName: "trash")
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("Delete report and audio clip")
            }
            .padding(.top, 2)
        }
        .padding(7)
        .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
    }

    private var footer: some View {
        HStack(spacing: 8) {
            Button("Open Folder") {
                vm.openFolder(in: controller)
            }
            .controlSize(.small)

            Button(vm.copiedSummary ? "Copied" : "Copy Summary") {
                vm.copySummary()
            }
            .controlSize(.small)
            .disabled(vm.reports.isEmpty)

            Spacer()

            Button("Done", action: dismiss)
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
        }
    }

    private func eventMetricsLine(_ ev: RecentWakeEvent) -> String {
        var parts = [String(format: "Wake %.3f / %.2f", ev.stage1Score, ev.stage1Cutoff)]
        if let v = ev.voiceMatchScore, let vt = ev.voiceMatchThreshold {
            parts.append(String(format: "Voice %.2f / %.2f", v, vt))
        }
        parts.append(String(format: "%.1f dBFS", ev.peakRmsDb))
        return parts.joined(separator: " · ")
    }

    private func eventDetailLine(_ ev: RecentWakeEvent) -> String? {
        var parts: [String] = []
        if let t = ev.speechTranscript, !t.isEmpty {
            parts.append("Heard \"\(t)\"")
        }
        if let dev = ev.deviceName, !dev.isEmpty {
            parts.append(dev)
        }
        if let app = ev.frontmostApp, !app.isEmpty {
            parts.append(app)
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private func reportMetricsLine(_ r: FalsePositiveReport) -> String {
        var parts: [String] = []
        if let s = r.stage1Score, let c = r.stage1Cutoff {
            parts.append(String(format: "wake %.3f/%.2f", s, c))
        } else if r.manual {
            parts.append("manual")
        }
        if let v = r.voiceMatchScore, let vt = r.voiceMatchThreshold {
            parts.append(String(format: "voice %.2f/%.2f", v, vt))
        }
        if let t = r.speechTranscript, !t.isEmpty {
            parts.append("heard \"\(t)\"")
        }
        if r.audioFile != nil {
            parts.append("WAV")
        }
        return parts.joined(separator: " · ")
    }
}

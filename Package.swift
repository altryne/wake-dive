// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "WakeDive",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "WakeDiveCore", targets: ["WakeDiveCore"]),
        .executable(name: "WakeDive", targets: ["WakeDive"]),
        .executable(name: "wakedive-cli", targets: ["wakedive-cli"]),
    ],
    targets: [
        .target(
            name: "CMicroFrontend",
            path: "Vendor/CMicroFrontend",
            sources: [
                "src/micro_frontend_wrapper.cc",
                "src/kissfft/kiss_fft.cc",
                "src/kissfft/tools/kiss_fftr.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/fft.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/fft_util.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/filterbank.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/filterbank_util.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/frontend.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/frontend_util.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/kiss_fft_int16.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/log_lut.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/log_scale.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/log_scale_util.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/noise_reduction.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/noise_reduction_util.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/pcan_gain_control.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/pcan_gain_control_util.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/window.cc",
                "src/tensorflow/lite/experimental/microfrontend/lib/window_util.cc",
            ],
            publicHeadersPath: "include",
            cxxSettings: [
                .define("FIXED_POINT", to: "16"),
                .headerSearchPath("src"),
                .headerSearchPath("src/kissfft"),
                .unsafeFlags(["-O3", "-Wno-unused-variable", "-Wno-sign-compare", "-Wno-deprecated-declarations", "-Wno-shorten-64-to-32"]),
            ]
        ),
        .target(
            name: "WakeDiveCore",
            dependencies: ["CMicroFrontend"],
            path: "Sources/WakeDiveCore",
            linkerSettings: [
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Accelerate"),
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("ServiceManagement"),
                .linkedFramework("Speech"),
            ]
        ),
        .executableTarget(
            name: "WakeDive",
            dependencies: ["WakeDiveCore"],
            path: "Sources/WakeDive"
        ),
        .executableTarget(
            name: "wakedive-cli",
            dependencies: ["WakeDiveCore"],
            path: "Sources/wakedive-cli"
        ),
        .testTarget(
            name: "WakeDiveCoreTests",
            dependencies: ["WakeDiveCore", "CMicroFrontend"],
            path: "Tests/WakeDiveCoreTests"
        ),
    ],
    cxxLanguageStandard: .cxx17
)

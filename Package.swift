// swift-tools-version: 5.9
import PackageDescription
import Foundation

let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()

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
        .systemLibrary(name: "BloodWake", path: "Sources/BloodWake"),
        .target(
            name: "WakeDiveCore",
            dependencies: ["BloodWake"],
            path: "Sources/WakeDiveCore",
            linkerSettings: [
                .unsafeFlags([root.appendingPathComponent("build/libwake.a").path]),
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Accelerate"),
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("IOKit"),
                .linkedFramework("CoreML"),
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
            dependencies: ["WakeDiveCore"],
            path: "Tests/WakeDiveCoreTests"
        ),
    ]
)

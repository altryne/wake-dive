import AppKit
import SwiftUI
import WakeDiveCore

/// AppKit-backed draggable `.app` icon that puts `Bundle.main.bundleURL` directly on
/// the dragging pasteboard (matching Finder) so it drops cleanly into System Settings'
/// Privacy & Security → Accessibility list.
struct DraggableAppIcon: NSViewRepresentable {
    var size: CGFloat = 56
    var url: URL = Bundle.main.bundleURL

    func makeNSView(context: Context) -> DraggableAppIconView {
        let view = DraggableAppIconView(frame: NSRect(x: 0, y: 0, width: size, height: size))
        view.configure(url: url, size: size)
        return view
    }

    func updateNSView(_ nsView: DraggableAppIconView, context: Context) {
        nsView.configure(url: url, size: size)
    }
}

final class DraggableAppIconView: NSView, NSDraggingSource {
    private var fileURL: URL = Bundle.main.bundleURL
    private var iconImage: NSImage = NSApp.applicationIconImage
    private var iconSize: CGFloat = 56
    private var mouseDownPoint: NSPoint?

    override var acceptsFirstResponder: Bool { true }
    override var mouseDownCanMoveWindow: Bool { false }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override var intrinsicContentSize: NSSize {
        NSSize(width: iconSize, height: iconSize)
    }

    func configure(url: URL, size: CGFloat) {
        self.fileURL = url
        self.iconSize = size
        let img = NSWorkspace.shared.icon(forFile: url.path)
        img.size = NSSize(width: size, height: size)
        self.iconImage = img
        self.toolTip = "Drag Wake Dive onto System Settings → Accessibility"
        invalidateIntrinsicContentSize()
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        let rect = NSRect(
            x: (bounds.width - iconSize) / 2,
            y: (bounds.height - iconSize) / 2,
            width: iconSize,
            height: iconSize
        )
        iconImage.draw(in: rect)
    }

    override func resetCursorRects() {
        addCursorRect(bounds, cursor: .openHand)
    }

    override func mouseDown(with event: NSEvent) {
        mouseDownPoint = convert(event.locationInWindow, from: nil)
        NSCursor.closedHand.set()
    }

    override func mouseUp(with event: NSEvent) {
        mouseDownPoint = nil
        NSCursor.openHand.set()
    }

    override func mouseDragged(with event: NSEvent) {
        guard let start = mouseDownPoint else { return }
        let cur = convert(event.locationInWindow, from: nil)
        guard hypot(cur.x - start.x, cur.y - start.y) >= 2 else { return }
        mouseDownPoint = nil

        let item = NSDraggingItem(pasteboardWriter: fileURL as NSURL)
        let dragRect = NSRect(
            x: (bounds.width - iconSize) / 2,
            y: (bounds.height - iconSize) / 2,
            width: iconSize,
            height: iconSize
        )
        item.setDraggingFrame(dragRect, contents: iconImage)
        beginDraggingSession(with: [item], event: event, source: self)
    }

    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation {
        .copy
    }
}

/// Small floating helper panel that stays above System Settings while granting Accessibility
/// so the user can drag the Wake Dive icon straight into the Accessibility list.
/// Auto-closes as soon as macOS trusts the app; zero timers or CPU while closed.
final class AccessibilityHelperWindowController: NSObject, NSWindowDelegate {
    static let shared = AccessibilityHelperWindowController()

    private var panel: NSPanel?
    private var pollTimer: Timer?
    private var onGranted: (() -> Void)?

    func show(onGranted: @escaping () -> Void) {
        self.onGranted = onGranted
        if panel == nil {
            let view = AccessibilityHelperView(
                appURL: Bundle.main.bundleURL,
                openSettings: { SkydiveTrigger.openAccessibilitySettings() },
                revealInFinder: { NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL]) },
                dismiss: { [weak self] in self?.close() }
            )
            let hosting = NSHostingController(rootView: view)
            let p = NSPanel(
                contentRect: NSRect(x: 0, y: 0, width: 300, height: 270),
                styleMask: [.titled, .closable, .nonactivatingPanel, .utilityWindow],
                backing: .buffered,
                defer: false
            )
            p.title = "Enable Accessibility"
            p.isFloatingPanel = true
            p.level = .floating
            p.hidesOnDeactivate = false
            p.isMovableByWindowBackground = true
            p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            p.contentViewController = hosting
            p.delegate = self
            if let screen = NSScreen.main ?? NSScreen.screens.first {
                let vf = screen.visibleFrame
                p.setFrameOrigin(NSPoint(x: vf.maxX - 340, y: vf.maxY - 340))
            } else {
                p.center()
            }
            self.panel = p
        }
        panel?.orderFrontRegardless()
        startPolling()
    }

    func close() {
        pollTimer?.invalidate()
        pollTimer = nil
        panel?.orderOut(nil)
    }

    func windowWillClose(_ notification: Notification) {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    private func startPolling() {
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] t in
            guard let self else {
                t.invalidate()
                return
            }
            if SkydiveTrigger.isAccessibilityTrusted(prompt: false) {
                t.invalidate()
                self.pollTimer = nil
                self.onGranted?()
                self.close()
            }
        }
    }
}

private struct AccessibilityHelperView: View {
    let appURL: URL
    let openSettings: () -> Void
    let revealInFinder: () -> Void
    let dismiss: () -> Void

    var body: some View {
        VStack(spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
                    .foregroundStyle(Color.accentColor.opacity(0.55))
                    .background(Color.accentColor.opacity(0.06), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                VStack(spacing: 4) {
                    DraggableAppIcon(size: 64, url: appURL)
                    Text("Drag me into Accessibility")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 12)
            }
            .frame(height: 116)

            VStack(alignment: .leading, spacing: 5) {
                stepRow("1", "If Wake Dive is already listed, select it and click −.")
                stepRow("2", "Drag the icon above into the Accessibility list.")
                stepRow("3", "This window closes automatically once approved.")
            }
            .font(.caption)

            HStack(spacing: 8) {
                Button("Open Settings", action: openSettings)
                    .controlSize(.small)
                    .buttonStyle(.borderedProminent)
                Button("Reveal App", action: revealInFinder)
                    .controlSize(.small)
                Spacer()
                Button("Done", action: dismiss)
                    .controlSize(.small)
            }
        }
        .padding(16)
        .frame(width: 300)
    }

    private func stepRow(_ num: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Text(num)
                .font(.caption2.weight(.bold).monospacedDigit())
                .frame(width: 16, height: 16)
                .background(Color.secondary.opacity(0.18), in: Circle())
            Text(text)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

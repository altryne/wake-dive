import AppKit
import Combine
import SwiftUI
import WakeDiveCore

@main
final class WakeDiveAppDelegate: NSObject, NSApplicationDelegate, NSPopoverDelegate {
    private var statusItem: NSStatusItem!
    private var popover: NSPopover!
    private var controller: WakeDiveController!
    private var settings: SettingsStore!
    private var stateCancellable: AnyCancellable?
    private var clickOutsideMonitor: Any?
    private var permissionPollTimer: Timer?

    static func main() {
        let app = NSApplication.shared
        let delegate = WakeDiveAppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        app.run()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Prevent duplicate instances
        if let bid = Bundle.main.bundleIdentifier {
            let running = NSRunningApplication.runningApplications(withBundleIdentifier: bid)
            if running.count > 1 {
                NSApplication.shared.terminate(nil)
                return
            }
        }

        settings = SettingsStore()
        controller = WakeDiveController(settings: settings)

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            btn.action = #selector(statusItemClicked(_:))
            btn.target = self
            btn.sendAction(on: [.leftMouseUp, .rightMouseUp])
            updateIcon(for: controller.state)
        }

        popover = NSPopover()
        popover.behavior = .transient
        popover.animates = false
        popover.delegate = self
        popover.contentViewController = NSHostingController(
            rootView: SettingsView(controller: controller, settings: settings)
        )

        stateCancellable = controller.$state
            .receive(on: DispatchQueue.main)
            .sink { [weak self] st in
                self?.updateIcon(for: st)
            }

        controller.start()
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            FalsePositiveWindowController.shared.close()
        }
        controller.stop()
    }

    private func updateIcon(for state: ListenerState) {
        guard let btn = statusItem.button else { return }
        let cfg = NSImage.SymbolConfiguration(pointSize: 13, weight: .medium)
        let img = NSImage(systemSymbolName: state.symbolName, accessibilityDescription: "Wake Dive: \(state.label)")?
            .withSymbolConfiguration(cfg)
        img?.isTemplate = true
        btn.image = img
        btn.toolTip = "Wake Dive — \(state.label)"
        btn.appearsDisabled = !state.isListening && state != .triggering
    }

    @objc private func statusItemClicked(_ sender: NSStatusBarButton) {
        guard let event = NSApp.currentEvent else {
            togglePopover(sender)
            return
        }
        if event.type == .rightMouseUp {
            let menu = NSMenu()
            let toggleItem = NSMenuItem(
                title: settings.config.enabled ? "Pause Listening" : "Resume Listening",
                action: #selector(toggleEnabled),
                keyEquivalent: ""
            )
            toggleItem.target = self
            menu.addItem(toggleItem)

            let wakeItem = NSMenuItem(
                title: "Wake Skydive (Voice)",
                action: #selector(triggerNow),
                keyEquivalent: ""
            )
            wakeItem.target = self
            menu.addItem(wakeItem)

            let fpTitle = controller.latestUnflaggedWake != nil
                ? "Flag Last Wake as False Positive…"
                : "Log False Positive…"
            let fpItem = NSMenuItem(
                title: fpTitle,
                action: #selector(openFalsePositives),
                keyEquivalent: ""
            )
            fpItem.target = self
            menu.addItem(fpItem)

            menu.addItem(.separator())
            let quitItem = NSMenuItem(title: "Quit Wake Dive", action: #selector(quit), keyEquivalent: "q")
            quitItem.target = self
            menu.addItem(quitItem)

            statusItem.menu = menu
            statusItem.button?.performClick(nil)
            statusItem.menu = nil
        } else {
            togglePopover(sender)
        }
    }

    private func togglePopover(_ sender: NSStatusBarButton) {
        if popover.isShown {
            closePopover()
        } else {
            popover.show(relativeTo: sender.bounds, of: sender, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
            clickOutsideMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
                self?.closePopover()
            }
        }
    }

    private func closePopover() {
        popover.performClose(nil)
        cleanupPopoverObservers()
    }

    private func cleanupPopoverObservers() {
        controller.isMeterVisible = false
        controller.refreshRecentWakeState()
        permissionPollTimer?.invalidate()
        permissionPollTimer = nil
        if let m = clickOutsideMonitor {
            NSEvent.removeMonitor(m)
            clickOutsideMonitor = nil
        }
    }

    func popoverWillShow(_ notification: Notification) {
        controller.isMeterVisible = true
        controller.refreshRecentWakeState()
        controller.refreshPermissions(reconcileIfMicChanged: true)
        controller.refreshVoiceMatchState()
        controller.refreshFalsePositiveCount()
        controller.refreshDevices()
        startPermissionPollIfNeeded()
    }

    func popoverDidClose(_ notification: Notification) {
        cleanupPopoverObservers()
    }

    private func startPermissionPollIfNeeded() {
        permissionPollTimer?.invalidate()
        permissionPollTimer = nil
        guard !controller.hasMicPermission || !controller.hasAccessibilityPermission else { return }
        permissionPollTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] t in
            guard let self, self.popover.isShown else {
                t.invalidate()
                self?.permissionPollTimer = nil
                return
            }
            self.controller.refreshPermissions(reconcileIfMicChanged: true)
            if self.controller.hasMicPermission && self.controller.hasAccessibilityPermission {
                t.invalidate()
                self.permissionPollTimer = nil
            }
        }
    }

    @objc private func toggleEnabled() {
        controller.toggleEnabled()
    }

    @objc private func triggerNow() {
        controller.triggerManually()
    }

    @objc private func openFalsePositives() {
        let id = controller.latestUnflaggedWake?.id
        Task { @MainActor [weak self] in
            self?.controller.openFalsePositivePanel(preselectEventID: id)
        }
    }

    @objc private func quit() {
        NSApplication.shared.terminate(nil)
    }
}

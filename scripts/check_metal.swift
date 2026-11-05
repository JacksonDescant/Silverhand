// Native GPU diagnostic independent of Unity, Meta XR and Python/MLX.
// Run outside a restrictive sandbox: make metal-check
import Foundation
import Metal
import Darwin

guard let device = MTLCreateSystemDefaultDevice() else {
    print("FAIL: no Metal device available")
    exit(1)
}
let queue = device.makeCommandQueue()
let event = device.makeSharedEvent()
print("device: \(device.name)")
print("command_queue: \(queue != nil)")
print("shared_event: \(event != nil)")
guard queue != nil && event != nil else {
    print("FAIL: native Metal resource creation failed outside the application stack.")
    print("Save work, restart macOS, then repeat. Check Apple software updates if it persists.")
    print("This does not establish the cause of an XR passthrough failure.")
    exit(1)
}
print("OK: native Metal queue and shared event created; XR still requires a Play Mode check.")

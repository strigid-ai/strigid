#ifndef GUFO_CORE_PLATFORM_PAGE_PIN_HPP_
#define GUFO_CORE_PLATFORM_PAGE_PIN_HPP_

#include <cstddef>
#include <cstdint>

namespace gufo::platform {

/// Pins host pages for DMA, reducing request-side page faults. Returns a
/// non-negative pin token, or -1 when pinning is unavailable. The pin owns
/// no memory; callers keep the allocation alive until UnpinHostPages().
int PinHostPages(void* data, std::size_t bytes) noexcept;

/// Releases a pin from PinHostPages(). A negative token is ignored.
void UnpinHostPages(int pin) noexcept;

/// Keeps the addresses [address, address + bytes) of this process unused, so
/// no later allocation or mapping gets one of them. Needed on Windows, where
/// the device runtime gives registered host memory device addresses that it
/// does not reserve for the CPU, but looks up in every pointer it is given.
/// False when the process already uses one of them. On Linux the runtime
/// reserves them itself, so this does nothing there and returns true.
bool HoldAddresses(const void* address, std::size_t bytes) noexcept;

/// Ends a successful HoldAddresses() of `address`.
void ReleaseHeldAddresses(const void* address) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_PAGE_PIN_HPP_

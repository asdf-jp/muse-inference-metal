#pragma once
#include <mlx/backend/metal/device.h>
#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>
#include <cstdio>
#include <string>
namespace ox {
struct DeviceProfile {
  std::string name;
  std::string architecture;
  int cores;
  bool apple10;
  bool nax;
  bool enabled;
};
inline int core_count() {
  auto service=IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("IOAccelerator"));
  if(!service)return 0;
  auto value=IORegistryEntryCreateCFProperty(service,CFSTR("gpu-core-count"),kCFAllocatorDefault,0);
  IOObjectRelease(service);
  int count=0;
  if(value) {
    if(CFGetTypeID(value)==CFNumberGetTypeID())
      CFNumberGetValue(static_cast<CFNumberRef>(value),kCFNumberIntType,&count);
    CFRelease(value);
  }
  return count;
}

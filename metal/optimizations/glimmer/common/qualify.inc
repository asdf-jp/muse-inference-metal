inline const DeviceProfile& profile() {
  static const auto result=[](){
    namespace mx=::mlx::core;
    auto& device=mx::metal::device(mx::Device::gpu);
    auto* gpu=device.mtl_device();
    DeviceProfile p{gpu->name()->utf8String(),device.get_architecture(),core_count(),
        gpu->supportsFamily(MTL::GPUFamilyApple10),mx::metal::is_nax_available(),false};
    p.enabled=p.name=="Apple M5 Ultra" && p.cores==80 && p.apple10 && p.nax;

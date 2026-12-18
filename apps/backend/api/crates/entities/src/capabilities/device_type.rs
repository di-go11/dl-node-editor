#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub enum DeviceType {
    Cpu,
    Cuda,
}
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Device {
    pub name: String,
    pub index: u32,
    pub device_type: DeviceType,
    // bf16 の計算ができるか。C++ の isBf16Supported の結果(CPU は false、CUDA は compute capability 8.0 以上)
    pub bf16_supported: bool,
}

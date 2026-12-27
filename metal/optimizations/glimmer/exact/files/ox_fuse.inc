
struct OxForward;
inline thread_local OxForward* oxForward=nullptr;
struct OxForward {
  OxForward* before;
  std::optional<array> input;
  std::vector<array> ready;
  explicit OxForward(bool enable):before(oxForward) {
    if(enable)oxForward=this;
  }
  ~OxForward(){oxForward=before;}
  OxForward(const OxForward&)=delete;
  OxForward& operator=(const OxForward&)=delete;
  bool matches(const array& r,int m) const {
    return input && r.id()==input->id() && r.shape()==Shape{1,m,6656} &&
           r.dtype()==bfloat16 && ready.size()==2 &&
           ready[0].shape()==Shape{m,6656} && ready[1].shape()==Shape{m,1};
  }
  std::vector<array> take() {
    input.reset();
    return std::move(ready);
  }
};

struct OxNeighbor;
inline thread_local OxNeighbor* oxNeighbor=nullptr;
struct OxNeighbor {
  OxNeighbor* parent;
  std::optional<array> gate,pair;
  explicit OxNeighbor(bool active):parent(oxNeighbor){
    if(active)oxNeighbor=this;
  }
  ~OxNeighbor(){oxNeighbor=parent;}
  OxNeighbor(const OxNeighbor&)=delete;
  OxNeighbor& operator=(const OxNeighbor&)=delete;
  bool accepts(const array& x) const {
    return gate && pair && gate->id()==x.id() &&
       pair->shape()==Shape{1,x.shape(1),39936} && pair->dtype()==bfloat16;
  }
};

struct OxResidual {
  int m=0;
  size_t finish=SIZE_MAX;
  std::optional<array> epsilon;
  float eps=0.f;
  static bool same(const array& x,int width) {
    return x.dtype()==bfloat16 && x.ndim()==3 && x.shape(0)==1 &&
        x.shape(1)>=1 && x.shape(1)<=512 && x.shape(2)==width;
  }
  std::vector<array> joined_inputs, joined_outputs;
  std::optional<array> second_epsilon;
  float eps2 = 0.f;

  static bool rms_path(const Instruction* p, uint32_t n) {
    if (p[0].op!=OpCode::ASTYPE || p[1].op!=OpCode::RMS_NORM || p[2].op!=OpCode::ASTYPE)
      return false;
    const auto& in=p[0].get<AsTypeNode>();
    const auto& op=p[1].get<RMSNormNode>();
    const auto& out=p[2].get<AsTypeNode>();
    return in.scalar_type==6 && out.scalar_type==15 &&
           in.out.idx==op.x.idx && op.out.idx==out.x.idx && op.weight && op.weight->idx<n;
  }
  bool can_join(const Instruction* p, ExecutionState& st) {
    if (p[3].op!=OpCode::ADD || !rms_path(p,st.num_constants) ||
        !rms_path(p+4,st.num_constants)) return false;
    const auto& add=p[3].get<AddNode>();
    if (p[2].get<AsTypeNode>().out.idx!=add.b.idx ||
        p[4].get<AsTypeNode>().x.idx!=add.out.idx ||
        add.a.idx==p[0].get<AsTypeNode>().out.idx ||
        add.a.idx==p[1].get<RMSNormNode>().out.idx || add.a.idx==add.b.idx) return false;
    const auto& a=p[1].get<RMSNormNode>();
    const auto& b=p[5].get<RMSNormNode>();
    const auto& x=st.const_tensor_ref(p[0].get<AsTypeNode>().x);
    const auto& r=st.const_tensor_ref(add.a);
    const auto& w=st.const_tensor_ref(*a.weight);
    const auto& z=st.const_tensor_ref(*b.weight);
    if (x.shape()!=r.shape() || !same(x,6656) || !same(r,6656) || w.dtype()!=float32 || z.dtype()!=float32 ||
        w.shape()!=Shape{6656} || z.shape()!=Shape{6656}) return false;
    if(!epsilon || eps!=a.eps) {
      eps=a.eps;
      epsilon.emplace(std::initializer_list<float>{eps},float32);
    }
    if(!second_epsilon || eps2!=b.eps) {
      eps2=b.eps;
      second_epsilon.emplace(std::initializer_list<float>{eps2},float32);
    }
    m=x.shape(1);
    joined_inputs={x,w,*epsilon,r,z,*second_epsilon};
    return true;
  }

  void before(const std::vector<Instruction>& plan,size_t i,ExecutionState& st) {
    if(finish==SIZE_MAX && i+6<plan.size() && plan[i].op==OpCode::ASTYPE &&
        can_join(&plan[i],st)) finish=i+6;
  }
  void after(const Instruction& op,size_t i,ExecutionState& st,StreamOrDevice s) {
    if(finish==SIZE_MAX)return;
    if(i+3==finish) {
      const auto dst=op.get<AddNode>().out;
      const auto& sum=st.const_tensor_ref(dst);
      if(sum.shape()!=joined_inputs[0].shape() || sum.dtype()!=bfloat16) {
        finish=SIZE_MAX;joined_inputs.clear();return;
      }
      if(oxForward && (m<=8  || (m==ox::target_rows && m<=128 && m%8==0))) {
        const char* name="ox_resid_codes";
        auto it=st.metal_kernels.find(name);
        if(it==st.metal_kernels.end())
          it=st.metal_kernels.emplace(name,::mlx::core::fast::metal_kernel(
            name,{"x","weight","eps","skip","weight2","eps2"},{"result","sum_out","q","s"},
            R"oxdual(// The 6656-element path is MLX rms_looped<float,4>, 1024 threads.
// The division receives a runtime axis length; never replace by a constant
// reciprocal. Preserve multiplication and addition as distinct instructions.
#pragma clang fp contract(off) reassociate(off)
constexpr uint width = 6656/4;
const uint t = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const device bfloat4* src = (const device bfloat4*)x + row*width;
const device float4* gain = (const device float4*)weight;
device bfloat4* dst = (device bfloat4*)result + row*width;
threadgroup float partial[32];
float4 raw[2];
float ss=0.f;
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j){
  const uint i=t+j*1024;
  if(i<width){
    raw[j]=float4(src[i]);
    #pragma clang loop unroll(full)
    for(ushort k=0;k<4;++k) ss+=raw[j][k]*raw[j][k];
  }
}
ss=simd_sum(ss);
if (!lane) partial[sg]=ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total=simd_sum(partial[lane]);
float inv=precise::rsqrt(total/float(x_shape[2])+eps[0]);

const device bfloat4* addend=(const device bfloat4*)skip+row*width;
device bfloat4* sum_dst=(device bfloat4*)sum_out+row*width;
const device float4* gain2=(const device float4*)weight2;
threadgroup float groups[32];
ss=0.f;
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j) {
  const uint i=t+j*1024;
  if(i<width) {
    bfloat4 unit=bfloat4(gain[i]*(raw[j]*inv));
    bfloat4 value=bfloat4(float4(addend[i])+float4(unit));
    sum_dst[i]=value;
    raw[j]=float4(value);
    #pragma clang loop unroll(full)
    for(ushort k=0;k<4;++k) ss+=raw[j][k]*raw[j][k];
  }
}
ss=simd_sum(ss);
if (!lane) groups[sg]=ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv2=precise::rsqrt(simd_sum(groups[lane])/float(x_shape[2])+eps2[0]);
threadgroup uint maxima[32];
uint highest=0;
bfloat4 unit[2];
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j) {
  const uint i=t+j*1024;
  if(i<width){
    unit[j]=bfloat4(gain2[i]*(raw[j]*inv2));
    dst[i]=unit[j];
    const ushort4 u=as_type<ushort4>(unit[j])&ushort(0x7fff);
    highest=max(highest,uint(max(max(u.x,u.y),max(u.z,u.w))));
  }
}
highest=simd_max(highest);
if(!lane)maxima[sg]=highest;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint peak=simd_max(maxima[lane]);
const float amax=as_type<float>(min(peak,0x7f80u)<<16);
const float scale=float(half(max(amax*(1.f/127.f),0x1p-24f)));
const bool bad=as_type<uint>(scale)==0x7f800000u;
if(!t)s[row]=bad?as_type<float>(0x7fc00000u):scale;
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j) {
  const uint i=t+j*1024;
  if(i<width) {
    const float4 r=precise::divide(float4(unit[j]),float4(scale));
    ((device half4*)q)[row*width+i]=bad?half4(0):half4(clamp(rint(r),-127.f,127.f));
  }
}
)oxdual",R"oxdual(#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
)oxdual",true,false)).first;
        joined_outputs=it->second(joined_inputs,{sum.shape(),sum.shape(),{m,6656},{m,1}},
             {bfloat16,bfloat16,float16,float32},{1024,m,1},{1024,1,1},{},std::nullopt,false,s);
        oxForward->input=joined_outputs[0];
        oxForward->ready={joined_outputs[2],joined_outputs[3]};
        joined_outputs.pop_back();
        joined_outputs.pop_back();
      } else {
      const char* name="ox_resid_bf";
      auto it=st.metal_kernels.find(name);
      if (it==st.metal_kernels.end()) {
        it=st.metal_kernels.emplace(name,::mlx::core::fast::metal_kernel(
            name,{"x","weight","eps","skip","weight2","eps2"},{"result","sum_out"},
            R"oxdual(// The 6656-element path is MLX rms_looped<float,4>, 1024 threads.
// The division receives a runtime axis length; never replace by a constant
// reciprocal. Preserve multiplication and addition as distinct instructions.
#pragma clang fp contract(off) reassociate(off)
constexpr uint width = 6656/4;
const uint t = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const device bfloat4* src = (const device bfloat4*)x + row*width;
const device float4* gain = (const device float4*)weight;
device bfloat4* dst = (device bfloat4*)result + row*width;
threadgroup float partial[32];
float4 raw[2];
float ss=0.f;
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j){
  const uint i=t+j*1024;
  if(i<width){
    raw[j]=float4(src[i]);
    #pragma clang loop unroll(full)
    for(ushort k=0;k<4;++k) ss+=raw[j][k]*raw[j][k];
  }
}
ss=simd_sum(ss);
if (!lane) partial[sg]=ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total=simd_sum(partial[lane]);
float inv=precise::rsqrt(total/float(x_shape[2])+eps[0]);

const device bfloat4* addend=(const device bfloat4*)skip+row*width;
device bfloat4* sum_dst=(device bfloat4*)sum_out+row*width;
const device float4* gain2=(const device float4*)weight2;
threadgroup float groups[32];
ss=0.f;
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j) {
  const uint i=t+j*1024;
  if(i<width) {
    bfloat4 unit=bfloat4(gain[i]*(raw[j]*inv));
    bfloat4 value=bfloat4(float4(addend[i])+float4(unit));
    sum_dst[i]=value;
    raw[j]=float4(value);
    #pragma clang loop unroll(full)
    for(ushort k=0;k<4;++k) ss+=raw[j][k]*raw[j][k];
  }
}
ss=simd_sum(ss);
if (!lane) groups[sg]=ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv2=precise::rsqrt(simd_sum(groups[lane])/float(x_shape[2])+eps2[0]);
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j) {
  const uint i=t+j*1024;
  if(i<width) dst[i]=bfloat4(gain2[i]*(raw[j]*inv2));
}
)oxdual",R"oxdual(#include <metal_stdlib>
using namespace metal;
)oxdual",true,false)).first;
      }
      joined_outputs=it->second(joined_inputs,{sum.shape(),sum.shape()},
          {bfloat16,bfloat16},{1024,m,1},{1024,1,1},{},std::nullopt,false,s);
      }
      joined_inputs.clear();
      
      st.set_tensor(dst,std::move(joined_outputs[1]));
      joined_outputs.pop_back();
    } else if(i==finish) {
      auto dst=op.get<AsTypeNode>().out;
      const auto& y=st.const_tensor_ref(dst);
      if(y.shape()==joined_outputs.front().shape() && y.dtype()==bfloat16){
        
        st.set_tensor(dst,std::move(joined_outputs[0]));
      }
      joined_outputs.clear();
      finish=SIZE_MAX;
    }
  }
};

struct OxFusion {
  static constexpr unsigned mask=3;
  size_t finish=SIZE_MAX;
  int width=0, m=0;
  std::vector<array> source;
  std::optional<array> epsilon;
  float eps=0.f;
  static bool same(const array& x, int d) {
    return x.dtype()==bfloat16 && x.ndim()==3 && x.shape(0)==1 &&
        x.shape(1)>=1 && x.shape(1)<=512 && x.shape(2)==d;
  }
  static bool next_linear(const Instruction* p) {
    return p[0].op==OpCode::SYM_SIZE && p[1].op==OpCode::DEVICE_HAS_NAX &&
           p[2].op==OpCode::HELION_LINEAR_KERNELS_ENABLED && p[3].op==OpCode::IF;
  }

  void before(const std::vector<Instruction>& chain, size_t i, ExecutionState& st) {
    if (width) return;
    auto p=&chain[i];
    if ((mask&1) && p->op==OpCode::SLICE && i+11<chain.size() &&
        p[1].op==OpCode::SLICE && p[2].op==OpCode::ASTYPE &&
        p[3].op==OpCode::SIGMOID && p[4].op==OpCode::MULTIPLY &&
        p[5].op==OpCode::ASTYPE && p[6].op==OpCode::MULTIPLY &&
        p[7].op==OpCode::ASTYPE && next_linear(p+8)) {
      const auto& a=p[0].get<SliceNode>();
      const auto& b=p[1].get<SliceNode>();
      const auto& gate=p[2].get<AsTypeNode>();
      const auto& sig=p[3].get<SigmoidNode>();
      const auto& silu=p[4].get<MultiplyNode>();
      const auto& up=p[5].get<AsTypeNode>();
      const auto& mul=p[6].get<MultiplyNode>();
      const auto& out=p[7].get<AsTypeNode>();
      auto fixed=[](const auto& arg, int64_t v) {
        const auto* p=std::get_if<int64_t>(&arg); return p && *p==v;
      };
      if (a.x.idx!=b.x.idx || a.out.idx==a.x.idx || a.out.idx==b.out.idx ||
          !fixed(a.axis,2) || !fixed(b.axis,2) || a.step!=1 || b.step!=1 ||
          !fixed(a.start,0) || !fixed(a.stop,19968) ||
          !fixed(b.start,19968) || !fixed(b.stop,INT64_MAX) ||
          gate.scalar_type!=6 || up.scalar_type!=6 || out.scalar_type!=15 ||
          gate.x.idx!=a.out.idx || gate.out.idx==b.out.idx ||
          sig.x.idx!=gate.out.idx || sig.out.idx==gate.out.idx || sig.out.idx==b.out.idx ||
          silu.a.idx!=gate.out.idx || silu.b.idx!=sig.out.idx || silu.out.idx==b.out.idx ||
          up.x.idx!=b.out.idx || up.out.idx==silu.out.idx ||
          mul.a.idx!=silu.out.idx || mul.b.idx!=up.out.idx || out.x.idx!=mul.out.idx)
        return;
      const auto& x=st.const_tensor_ref(a.x);
      if (!same(x,39936)) return;
      width=19968;
      finish=i+7;
      source.push_back(x);
      m=x.shape(1);
    } else if ((mask&2) && p->op==OpCode::ASTYPE && i+6<chain.size() &&
               p[1].op==OpCode::RMS_NORM && p[2].op==OpCode::ASTYPE &&
               next_linear(p+3)) {
      const auto& cast=p[0].get<AsTypeNode>();
      const auto& rms=p[1].get<RMSNormNode>();
      const auto& out=p[2].get<AsTypeNode>();
      if (cast.scalar_type!=6 || out.scalar_type!=15 || rms.x.idx!=cast.out.idx ||
          out.x.idx!=rms.out.idx || !rms.weight || rms.weight->idx>=st.num_constants)
        return;
      const auto& x=st.const_tensor_ref(cast.x);
      const auto& w=st.const_tensor_ref(*rms.weight);
      if (!same(x,6656) || w.dtype()!=float32 || w.shape()!=Shape{6656}) return;
      width=6656;
      finish=i+2;
      if (!epsilon || eps!=rms.eps) {
        eps=rms.eps;
        epsilon.emplace(std::initializer_list<float>{eps},float32);
      }
      source={x,w,*epsilon};
      m=x.shape(1);
    }
  }


  void after(const Instruction& op,size_t i,ExecutionState& st,StreamOrDevice s) {
    if(finish!=i)return;
    finish=SIZE_MAX;
    const Tid dst=op.get<AsTypeNode>().out;
    const auto& result=st.const_tensor_ref(dst);
    const int k=width;
    width=0;
    if(!same(result,k) || result.shape(1)!=m){source.clear();return;}

    if(k==19968){
      const char* key="ox_gate_bf";
      auto it=st.metal_kernels.find(key);
      if(it==st.metal_kernels.end()){
        auto kernel=::mlx::core::fast::metal_kernel(key,{"x"},{"result"},
            R"oxmet(// Original PTE: BF16->FP32, sigmoid, mul, BF16->FP32, mul, FP32->BF16.
// metal/kernels/unary_ops.h::Sigmoid uses precise::exp(abs(x)) on both signs.
#pragma clang fp contract(off) reassociate(off)
const uint c = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
constexpr uint width = 19968 / 4;
const device bfloat4* src = (const device bfloat4*)x + row*2*width;
float4 gate = float4(src[c]);
float4 up = float4(src[c+width]);
float4 z = 1.f / (1.f + precise::exp(abs(gate)));
float4 sig = select(1.f-z,z,gate<0.f);
((device bfloat4*)result)[row*width+c] = bfloat4((gate*sig)*up);
)oxmet",R"oxmet(#include <metal_stdlib>
using namespace metal;
)oxmet",true,false);
        it=st.metal_kernels.emplace(key,std::move(kernel)).first;
      }
      auto y=it->second(source,{result.shape()},{bfloat16},
          {4992,m,1},{128,1,1},{},std::nullopt,false,s);
      
      if(oxNeighbor){oxNeighbor->gate=y[0];oxNeighbor->pair=source[0];}
      st.set_tensor(dst,std::move(y[0]));
    }

    if(k==6656){
      const char* key="ox_norm_bf";
      auto it=st.metal_kernels.find(key);
      if(it==st.metal_kernels.end()){
        auto kernel=::mlx::core::fast::metal_kernel(key,{"x","weight","eps"},{"result"},
            R"oxmet(// The 6656-element path is MLX rms_looped<float,4>, 1024 threads.
// The division receives a runtime axis length; never replace by a constant
// reciprocal. Preserve multiplication and addition as distinct instructions.
#pragma clang fp contract(off) reassociate(off)
constexpr uint width = 6656/4;
const uint t = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const device bfloat4* src = (const device bfloat4*)x + row*width;
const device float4* gain = (const device float4*)weight;
device bfloat4* dst = (device bfloat4*)result + row*width;
threadgroup float partial[32];
float4 raw[2];
float ss=0.f;
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j){
  const uint i=t+j*1024;
  if(i<width){
    raw[j]=float4(src[i]);
    #pragma clang loop unroll(full)
    for(ushort k=0;k<4;++k) ss+=raw[j][k]*raw[j][k];
  }
}
ss=simd_sum(ss);
if (!lane) partial[sg]=ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total=simd_sum(partial[lane]);
float inv=precise::rsqrt(total/float(x_shape[2])+eps[0]);
#pragma clang loop unroll(full)
for(ushort j=0;j<2;++j) {
  const uint i=t+j*1024;
  if(i<width) dst[i]=bfloat4(gain[i]*(raw[j]*inv));
}
)oxmet",R"oxmet(#include <metal_stdlib>
using namespace metal;
)oxmet",true,false);
        it=st.metal_kernels.emplace(key,std::move(kernel)).first;
      }
      auto y=it->second(source,{result.shape()},{bfloat16},
          {1024,m,1},{1024,1,1},{},std::nullopt,false,s);
      
      st.set_tensor(dst,std::move(y[0]));
    }

    source.clear();
  }
};
// Q and K only, at the exact bit boundaries of the 8704-channel PTE.
// No dispatch if any axis, type, range, use, or learned multiplier is different.
struct OxQK {
  size_t finish=0;
  std::vector<array> inputs;
  bool enabled=true;
  int m=0;
  void begin(const std::vector<Instruction>& plan,size_t i,ExecutionState& st) {
    if(!enabled || finish || i<6 || i+7>=plan.size() ||
       plan[i].op!=OpCode::SLICE || plan[i+1].op!=OpCode::RMS_NORM) return;
    const auto* p=&plan[i+1];
    if(p[-7].op!=OpCode::SLICE || p[-6].op!=OpCode::RESHAPE ||
       p[-5].op!=OpCode::SLICE || p[-4].op!=OpCode::RESHAPE ||
       p[1].op!=OpCode::RMS_NORM || p[2].op!=OpCode::ASTYPE ||
       p[3].op!=OpCode::MULTIPLY || p[4].op!=OpCode::ASTYPE ||
       p[5].op!=OpCode::TRANSPOSE || p[6].op!=OpCode::TRANSPOSE) return;
    auto& u=p[-7].get<SliceNode>();auto& v=p[-5].get<SliceNode>();
    auto& a=p[-6].get<ReshapeNode>();auto& b=p[-4].get<ReshapeNode>();
    auto& q=p[0].get<RMSNormNode>();auto& k=p[1].get<RMSNormNode>();
    auto& high=p[2].get<AsTypeNode>();auto& mul=p[3].get<MultiplyNode>();
    auto& low=p[4].get<AsTypeNode>();
    if(u.x.idx!=v.x.idx || u.x.idx!=p[-1].get<SliceNode>().x.idx ||
       a.x.idx!=u.out.idx || b.x.idx!=v.out.idx || q.x.idx!=a.out.idx || k.x.idx!=b.out.idx ||
       q.weight || k.weight || q.out.idx!=high.x.idx || high.out.idx!=mul.a.idx ||
       mul.b.idx>=st.num_constants || mul.out.idx!=low.x.idx ||
       high.scalar_type!=6 || low.scalar_type!=15 ||
       p[5].get<TransposeNode>().x.idx!=low.out.idx || p[6].get<TransposeNode>().x.idx!=k.out.idx) return;
    const auto& x=st.const_tensor_ref(u.x);
    const auto& scale=st.const_tensor_ref(mul.b);
    if(x.ndim()!=3 || x.shape(0)!=1 || x.shape(2)!=8704 || x.dtype()!=bfloat16 ||
       scale.ndim()!=0 || scale.dtype()!=float32) return;
    m=x.shape(1);
    if(m<1 || m>512)return;
    auto valid=[&](const SliceNode& n,int l,int h){
      int axis=resolve_int(n.axis,st);
      return n.step==1 && (axis==-1 || axis==2) &&
        resolve_int(n.start,st)==l && resolve_int(n.stop,st)==h;
    };
    if(!valid(u,0,4096) || !valid(v,4096,4352))return;
    if(st.const_tensor_ref(q.x).shape()!=Shape{1,m,32,128} ||
       st.const_tensor_ref(k.x).shape()!=Shape{1,m,2,128})return;
    inputs={x,scale,array({q.eps,k.eps},float32)};
    finish=i+5;
  }
  void after(const std::vector<Instruction>& plan,size_t i,ExecutionState& st,StreamOrDevice stream){
    if(!finish || finish!=i)return;
    finish=0;
    const Tid oq=plan[i].get<AsTypeNode>().out, ok=plan[i-3].get<RMSNormNode>().out;
    const auto& q=st.const_tensor_ref(oq);
    const auto& k=st.const_tensor_ref(ok);
    if(q.dtype()!=bfloat16 || q.shape()!=Shape{1,m,32,128} ||
       k.dtype()!=bfloat16 || k.shape()!=Shape{1,m,2,128}){inputs.clear();return;}
    constexpr auto key="ox_pair_norm4";
    auto it=st.metal_kernels.find(key);
    if(it==st.metal_kernels.end()){
      auto op=::mlx::core::fast::metal_kernel(key,{"source","multiplier","epsilons"},{"outq","outk"},
        R"m9par(
#pragma clang fp contract(off) reassociate(off)
const uint group=thread_position_in_grid.x/32;
const uint row=group/34, part=group%34;
const uint lane=thread_index_in_simdgroup;
const uint addr=row*(8704/4)+part*32+lane;
const bool isQ=part<32;
float4 x=float4(((const device bfloat4*)source)[addr]);
float sum=0.f;
#pragma clang loop unroll(full)
for(ushort i=0;i<4;++i)sum+=x[i]*x[i];
sum=simd_sum(sum);
// Mirror MLX rms_single_row with exactly 4 reads per thread, including its
// second reduction of one nonempty SIMD group and 31 initialized zeros.
sum=simd_sum(lane?0.f:sum);
float inv=precise::rsqrt(sum/128.f+epsilons[isQ?0:1]);
bfloat4 result=bfloat4(x*inv);
if(isQ) ((device bfloat4*)outq)[(row*32+part)*32+lane]=bfloat4(float4(result)*multiplier);
else ((device bfloat4*)outk)[(row*2+part-32)*32+lane]=result;
)m9par",R"m9par(
#include <metal_stdlib>
using namespace metal;
)m9par",true,false);
      it=st.metal_kernels.emplace(key,std::move(op)).first;
    }
    auto y=it->second(inputs,{q.shape(),k.shape()},{bfloat16,bfloat16},
        {m*1088,1,1},{128,1,1},{},std::nullopt,false,stream);
    inputs.clear();
    
    
    st.set_tensor(oq,y[0]);st.set_tensor(ok,y[1]);
  }
};
// Included by the private MLX interpreter, in namespace ops. Keep the
// original graph lazy. Replace only the final result, and only after checking
// the full data flow, including temporary-slot reuse between producers.
struct OxPoint {
  using V=std::vector<int32_t>;
  size_t finish=0;
  bool shift=false;
  int m=0;
  uint32_t id[24]{};
  std::vector<array> args;
  unsigned shifted=0,rotated=0,checked=0;

  bool edge(Tid t,int source,int consumer) const {
    if (source>=0 && id[source]!=t.idx) return false;
    for (int j=source+1;j<consumer;++j) if (id[j]==t.idx) return false;
    return true;
  }
  template<class T> bool pair(const Instruction* p,int i,int a,int b) const {
    const auto& n=p[i].get<T>();
    return edge(n.a,a,i) && edge(n.b,b,i);
  }
  bool shifted_match(const Instruction* p,ExecutionState& st,StreamOrDevice s){
    if(p[0].op!=OpCode::ASTYPE ||
        p[1].op!=OpCode::RESHAPE ||
        p[2].op!=OpCode::TAKE ||
        p[3].op!=OpCode::ASTYPE ||
        p[4].op!=OpCode::RESHAPE ||
        p[5].op!=OpCode::ASTYPE ||
        p[6].op!=OpCode::EXPAND_DIMS ||
        p[7].op!=OpCode::ADD ||
        p[8].op!=OpCode::TAKE ||
        p[9].op!=OpCode::MULTIPLY ||
        p[10].op!=OpCode::PAD ||
        p[11].op!=OpCode::SLICE ||
        p[12].op!=OpCode::TAKE ||
        p[13].op!=OpCode::MULTIPLY ||
        p[14].op!=OpCode::ADD ||
        p[15].op!=OpCode::RESHAPE ||
        p[16].op!=OpCode::ASTYPE) return false;
    id[0]=p[0].get<AsTypeNode>().out.idx;
    id[1]=p[1].get<ReshapeNode>().out.idx;
    id[2]=p[2].get<TakeNode>().out.idx;
    id[3]=p[3].get<AsTypeNode>().out.idx;
    id[4]=p[4].get<ReshapeNode>().out.idx;
    id[5]=p[5].get<AsTypeNode>().out.idx;
    id[6]=p[6].get<ExpandDimsNode>().out.idx;
    id[7]=p[7].get<AddNode>().out.idx;
    id[8]=p[8].get<TakeNode>().out.idx;
    id[9]=p[9].get<MultiplyNode>().out.idx;
    id[10]=p[10].get<PadNode>().out.idx;
    id[11]=p[11].get<SliceNode>().out.idx;
    id[12]=p[12].get<TakeNode>().out.idx;
    id[13]=p[13].get<MultiplyNode>().out.idx;
    id[14]=p[14].get<AddNode>().out.idx;
    id[15]=p[15].get<ReshapeNode>().out.idx;
    id[16]=p[16].get<AsTypeNode>().out.idx;
    const auto& a=p[0].get<AsTypeNode>();
    const auto& b=p[2].get<TakeNode>();
    const auto& d=p[5].get<AsTypeNode>();
    const auto& expand=p[6].get<ExpandDimsNode>();
    const auto& current=p[8].get<TakeNode>();
    const auto& pad=p[10].get<PadNode>();
    const auto& cut=p[11].get<SliceNode>();
    const auto& last=p[12].get<TakeNode>();
    auto fp=[&](int i,int src,Dtype ty) {
      const auto& node=p[i].get<AsTypeNode>();
      return edge(node.x,src,i) && resolve_dtype(node.scalar_type)==ty;
    };
    if (!fp(0,-1,float32) || !fp(3,2,float32) || !fp(5,-1,float32) || !fp(16,15,bfloat16) ||
        !edge(b.x,-1,2) || b.axis!=0 || b.index.kind || b.index.literal<0 || b.index.literal>1 ||
        !edge(expand.x,5,6) || expand.axis!=-1 || !pair<AddNode>(p,7,4,6) ||
        !edge(current.x,7,8) || current.axis!=2 || current.index.kind || current.index.literal ||
        !pair<MultiplyNode>(p,9,8,1) || !edge(pad.x,1,10) ||
        pad.mode!="constant" || pad.constant_value!=0 || std::signbit(pad.constant_value) ||
        resolve_ints(pad.pad_width,st)!=V{0,0,1,0,0,0,0,0} ||
        !edge(cut.x,10,11) || cut.step!=1 || resolve_int(cut.axis,st)!=1 ||
        resolve_int(cut.start,st)!=0 || resolve_int(cut.stop,st)!=16 ||
        !edge(last.x,7,12) || last.axis!=2 || last.index.kind || last.index.literal!=1 ||
        !pair<MultiplyNode>(p,13,12,11) || !pair<AddNode>(p,14,9,13)) return false;
    const auto& x=st.const_tensor_ref(a.x);
    const auto& w=st.const_tensor_ref(b.x);
    const auto& h=st.const_tensor_ref(d.x);
    if (x.ndim()!=3 || x.shape(0)<1 || x.shape(0)>1) return false;
    const int owners=x.shape(0);
    auto reshape=[&](int i,int src,V shape) {
      const auto& node=p[i].get<ReshapeNode>();
      return edge(node.x,src,i) && resolve_ints(node.shape,st)==shape;
    };
    if (x.dtype()!=bfloat16 || w.dtype()!=bfloat16 || h.dtype()!=bfloat16 ||
        x.shape()!=Shape{owners,16,6656} || w.shape()!=Shape{2,2,6656} ||
        h.shape()!=Shape{owners,16,2,416} ||
        !reshape(1,0,{owners,16,416,16}) || !reshape(4,3,{1,1,2,416,16}) ||
        !reshape(15,14,{owners,16,6656})) return false;
    args={x,take(w,int(b.index.literal),0,s),h};
    shift=true;
    m=owners*16;
    return true;
  }

  bool rotary_match(const Instruction* p,ExecutionState& st,StreamOrDevice s){
    if(p[0].op!=OpCode::ASTYPE ||
        p[1].op!=OpCode::SLICE ||
        p[2].op!=OpCode::SLICE ||
        p[3].op!=OpCode::MULTIPLY ||
        p[4].op!=OpCode::MULTIPLY ||
        p[5].op!=OpCode::SUBTRACT ||
        p[6].op!=OpCode::MULTIPLY ||
        p[7].op!=OpCode::MULTIPLY ||
        p[8].op!=OpCode::ADD ||
        p[9].op!=OpCode::STACK ||
        p[10].op!=OpCode::RESHAPE ||
        p[11].op!=OpCode::ASTYPE ||
        p[12].op!=OpCode::ASTYPE ||
        p[13].op!=OpCode::SLICE ||
        p[14].op!=OpCode::SLICE ||
        p[15].op!=OpCode::MULTIPLY ||
        p[16].op!=OpCode::MULTIPLY ||
        p[17].op!=OpCode::SUBTRACT ||
        p[18].op!=OpCode::MULTIPLY ||
        p[19].op!=OpCode::MULTIPLY ||
        p[20].op!=OpCode::ADD ||
        p[21].op!=OpCode::STACK ||
        p[22].op!=OpCode::RESHAPE ||
        p[23].op!=OpCode::ASTYPE) return false;
    id[0]=p[0].get<AsTypeNode>().out.idx;
    id[1]=p[1].get<SliceNode>().out.idx;
    id[2]=p[2].get<SliceNode>().out.idx;
    id[3]=p[3].get<MultiplyNode>().out.idx;
    id[4]=p[4].get<MultiplyNode>().out.idx;
    id[5]=p[5].get<SubtractNode>().out.idx;
    id[6]=p[6].get<MultiplyNode>().out.idx;
    id[7]=p[7].get<MultiplyNode>().out.idx;
    id[8]=p[8].get<AddNode>().out.idx;
    id[9]=p[9].get<StackNode>().out.idx;
    id[10]=p[10].get<ReshapeNode>().out.idx;
    id[11]=p[11].get<AsTypeNode>().out.idx;
    id[12]=p[12].get<AsTypeNode>().out.idx;
    id[13]=p[13].get<SliceNode>().out.idx;
    id[14]=p[14].get<SliceNode>().out.idx;
    id[15]=p[15].get<MultiplyNode>().out.idx;
    id[16]=p[16].get<MultiplyNode>().out.idx;
    id[17]=p[17].get<SubtractNode>().out.idx;
    id[18]=p[18].get<MultiplyNode>().out.idx;
    id[19]=p[19].get<MultiplyNode>().out.idx;
    id[20]=p[20].get<AddNode>().out.idx;
    id[21]=p[21].get<StackNode>().out.idx;
    id[22]=p[22].get<ReshapeNode>().out.idx;
    id[23]=p[23].get<AsTypeNode>().out.idx;
    const auto& x=st.const_tensor_ref(p[0].get<AsTypeNode>().x);
    if(x.ndim()!=4 || x.shape(2)<1) return false;
    m=x.shape(2);
    auto half=[&](int offset,int heads) {
      const auto& a=p[offset].get<AsTypeNode>();
      const auto& b=p[offset+11].get<AsTypeNode>();
      const auto& stack=p[offset+9].get<StackNode>();
      const auto& reshape=p[offset+10].get<ReshapeNode>();
      const auto& c=p[offset+3].get<MultiplyNode>();
      const auto& d=p[offset+4].get<MultiplyNode>();
      auto part=[&](int q,int first){
        const auto& cut=p[offset+q].get<SliceNode>();
        return edge(cut.x,offset,offset+q) && cut.step==2 && resolve_int(cut.axis,st)==3 &&
               resolve_int(cut.start,st)==first && resolve_int(cut.stop,st)>=128;
      };
      return edge(a.x,-1,offset) && resolve_dtype(a.scalar_type)==float32 &&
          part(1,0) && part(2,1) &&
          pair<MultiplyNode>(p,offset+3,offset+1,-1) &&
          pair<MultiplyNode>(p,offset+4,offset+2,-1) &&
          c.b.idx==p[3].get<MultiplyNode>().b.idx && d.b.idx==p[4].get<MultiplyNode>().b.idx &&
          pair<SubtractNode>(p,offset+5,offset+3,offset+4) &&
          pair<MultiplyNode>(p,offset+6,offset+1,-1) &&
          pair<MultiplyNode>(p,offset+7,offset+2,-1) &&
          p[offset+6].get<MultiplyNode>().b.idx==d.b.idx && p[offset+7].get<MultiplyNode>().b.idx==c.b.idx &&
          pair<AddNode>(p,offset+8,offset+6,offset+7) &&
          stack.tensors.size()==2 && stack.axis==-1 && edge(stack.tensors[0],offset+5,offset+9) &&
          edge(stack.tensors[1],offset+8,offset+9) && edge(reshape.x,offset+9,offset+10) &&
          resolve_ints(reshape.shape,st)==V{1,heads,m,128} &&
          edge(b.x,offset+10,offset+11) && resolve_dtype(b.scalar_type)==bfloat16;
    };
    if(m>512 || !half(0,32) || !half(12,2)) return false;
    const auto& y=st.const_tensor_ref(p[12].get<AsTypeNode>().x);
    const auto& c=st.const_tensor_ref(p[3].get<MultiplyNode>().b);
    const auto& d=st.const_tensor_ref(p[4].get<MultiplyNode>().b);
    if(x.dtype()!=bfloat16 || y.dtype()!=bfloat16 || x.shape()!=Shape{1,32,m,128} ||
       y.shape()!=Shape{1,2,m,128} || c.dtype()!=float32 || d.dtype()!=float32 ||
       c.shape()!=Shape{1,1,m,64} || c.shape()!=d.shape() || !edge({id[11]},11,24))
      return false;
    args={transpose(x,{0,2,1,3},s),transpose(y,{0,2,1,3},s),c,d};
    shift=false;
    return true;
  }

  void before(const std::vector<Instruction>& chain,size_t i,ExecutionState& st,StreamOrDevice s){
    if(finish || chain[i].op!=OpCode::ASTYPE || i+1>=chain.size()) return;
    const auto* p=&chain[i];
    if (chain.size()==786 && i+16<chain.size() &&
        p[1].op==OpCode::RESHAPE && shifted_match(p,st,s)) finish=i+16;
    else if(chain.size()==4334 && i+23<chain.size() &&
        p[1].op==OpCode::SLICE && rotary_match(p,st,s)) finish=i+23;
  }

  void after(size_t i,ExecutionState& st,StreamOrDevice s){
    if(!finish || i!=finish) return;
    finish=0;
    std::vector<array> results;
    if(shift) {
      
      const char* key="ox_shift_bf";
      auto it=st.metal_kernels.find(key);
      if(it==st.metal_kernels.end())
        it=st.metal_kernels.emplace(key,::mlx::core::fast::metal_kernel(key,{"X","W","H"},{"Out"},
            R"oxpoint(
#pragma clang fp contract(off) reassociate(off)
const uint c=thread_position_in_grid.x;
const uint t=thread_position_in_grid.y;
constexpr uint width=6656/4;
const uint offset=t*width+c;
const uint g=t*832+(c*(4)/16);
const device bfloat4* inputs=(const device bfloat4*)X;
const device bfloat4* weights=(const device bfloat4*)W;
float4 w0=float4(weights[c])+float(H[g]);
float4 w1=float4(weights[width+c])+float(H[g+416]);
float4 current=float4(inputs[offset]);
float4 previous=(t%16)?float4(inputs[offset-width]):float4(0);
float4 value=(w0*current)+(w1*previous);
((device bfloat4*)Out)[offset]=bfloat4(value);
)oxpoint",R"oxpoint(#include <metal_stdlib>
using namespace metal;
)oxpoint",true,false)).first;
      results=it->second(args,{{m/16,16,6656}},{bfloat16},{1664,m,1},{128,1,1},{},std::nullopt,false,s);

      ++shifted;
    } else {
      
      const char* key="ox_rotate_bf";
      auto it=st.metal_kernels.find(key);
      if(it==st.metal_kernels.end())
        it=st.metal_kernels.emplace(key,::mlx::core::fast::metal_kernel(key,{"Q","K","C","S"},{"Qout","Kout"},
            R"oxpoint(
#pragma clang fp contract(off) reassociate(off)
const uint v=thread_position_in_grid.x;
const uint r=thread_position_in_grid.y;
const uint n=threads_per_grid.y;
constexpr uint size=128/4;
const uint h=v/size, b=v%size;
const uint c=r*64+b*(4/2);
const bool q=h<32;
uint index=q ? (r*32+h)*size+b : (r*2+h-32)*size+b;
const device bfloat4* x=(const device bfloat4*)(q?Q:K);
float4 a=float4(x[index]);

float2 co=((const device float2*)C)[c/2],si=((const device float2*)S)[c/2];
float2 even=(a.xz*co)-(a.yw*si),odd=(a.xz*si)+(a.yw*co);
float4 result=float4(even.x,odd.x,even.y,odd.y);

device bfloat4* target=(device bfloat4*)(q?Qout:Kout);
const uint to=((q?h:h-32)*n+r)*size+b;
target[to]=bfloat4(result);
)oxpoint",R"oxpoint(#include <metal_stdlib>
using namespace metal;
)oxpoint",true,false)).first;
      results=it->second(args,{{1,32,m,128},{1,2,m,128}},{bfloat16,bfloat16},{1088,m,1},{128,1,1},{},std::nullopt,false,s);

      ++rotated;
    }
    auto replace=[&](int index,array a,const char* part){
      const Tid target{id[index]};
      const auto& prev=st.const_tensor_ref(target);
      if(prev.shape()!=a.shape() || prev.dtype()!=a.dtype())
        throw std::runtime_error("Unexpected fused result");
      
      st.set_tensor(target,std::move(a));
    };
    if (shift) replace(16,std::move(results.at(0)),"shift");
    else {
      replace(11,std::move(results.at(0)),"rotate_q");
      replace(23,std::move(results.at(1)),"rotate_k");
    }
    args.clear();
  }
};

struct OxGateCodes;
inline thread_local OxGateCodes* oxGateCodes=nullptr;
struct OxGateCodes {
  OxGateCodes* before;
  std::optional<array> input;
  std::vector<array> ready;
  explicit OxGateCodes(bool enable):before(oxGateCodes) {
    if(enable)oxGateCodes=this;
  }
  ~OxGateCodes(){oxGateCodes=before;}
  OxGateCodes(const OxGateCodes&)=delete;
  OxGateCodes& operator=(const OxGateCodes&)=delete;
  bool matches(const array& r,int m) const {
    return input && r.id()==input->id() && r.shape()==Shape{1,m,4096} &&
           r.dtype()==bfloat16 && ready.size()==2 &&
           ready[0].shape()==Shape{m,4096} && ready[1].shape()==Shape{m,1};
  }
  std::vector<array> take() {
    input.reset();
    return std::move(ready);
  }
};

struct OxHeadGate {
  std::vector<array> input;
  size_t finish=SIZE_MAX;
  static bool valid(const array& a) {
    return a.dtype()==bfloat16 && a.ndim()==4 && a.shape(0)==1 &&
           a.shape(1)>=1 && a.shape(1)<=512 && a.shape(2)==32 &&
           a.shape(3)==128 && a.strides(3)==1 &&
           a.strides(2)%4==0 && a.strides(1)%4==0 && a.offset()%8==0;
  }
  void before(const std::vector<Instruction>& chain,size_t j,ExecutionState& st) {
    if(j<3 || j+3>=chain.size() || chain[j].op!=OpCode::SIGMOID ||
       chain[j-3].op!=OpCode::UPDATE_AND_ATTEND || chain[j-2].op!=OpCode::TRANSPOSE ||
       chain[j-1].op!=OpCode::RESHAPE || chain[j+1].op!=OpCode::MULTIPLY ||
       chain[j+2].op!=OpCode::RESHAPE || chain[j+3].op!=OpCode::SYM_SIZE)return;
    auto& gate=chain[j].get<SigmoidNode>();
    auto& op=chain[j+1].get<MultiplyNode>();
    auto& result=chain[j+2].get<ReshapeNode>();
    if(gate.out.idx!=op.a.idx || gate.out.idx==op.b.idx ||
       chain[j-1].get<ReshapeNode>().out.idx!=gate.x.idx ||
       chain[j-2].get<TransposeNode>().out.idx!=op.b.idx || result.x.idx!=op.out.idx)return;
    const auto& l=st.const_tensor_ref(gate.x);
    const auto& r=st.const_tensor_ref(op.b);
    if(!valid(l)||!valid(r)||l.shape()!=r.shape())return;
    finish=j+2;
    input={l,r};
  }
  void after(const Instruction& op,ExecutionState& st,StreamOrDevice s) {
    finish=SIZE_MAX;
    auto args=std::move(input);
    const auto dst=op.get<ReshapeNode>().out;
    const auto& result=st.const_tensor_ref(dst);
    const int m=args[0].shape(1);
    if(result.dtype()!=bfloat16 || result.shape()!=Shape{1,m,4096} ||
       !(::mlx::core::to_stream(s).device==::mlx::core::Device::gpu))return;
    if(oxGateCodes && (m<=8 || (m==ox::target_rows && m<=128 && m%8==0))){
      static const auto both=::mlx::core::fast::metal_kernel("ox_gheads_t512w1q1",{"L","R"},{"q","s","O"},
          R"oxatt(// Same FP16 scale and integral codes as packed_int4_linear_activation_codes_fp16.
// Preserve the QDQ scheme. Hold the single row across the max-reduction barrier.
const uint tid=thread_index_in_threadgroup;
const uint row=threadgroup_position_in_grid.y;
const uint lane=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
constexpr int P=(K/4+THREADS-1)/THREADS;
constexpr int W=THREADS/32;
device half4* dst=reinterpret_cast<device half4*>(q)+row*(K/4);
threadgroup uint peaks[W];
bfloat4 values[P];
ushort4 largest(0);
#pragma clang loop unroll(full)
for(ushort i=0;i<P;++i) {
    const uint offset=tid+i*THREADS;
    bfloat4 v=offset<K/4?ox_att_gate(ox_read(L,row,offset,L_strides[1],L_strides[2]),
                  ox_read(R,row,offset,R_strides[1],R_strides[2])):bfloat4(bfloat(0.f));
    if(offset<K/4)((device bfloat4*)O)[row*1024+offset]=v;
    largest=max(largest,as_type<ushort4>(v)&ushort(0x7fff));
#if KEEP
    values[i]=v;
#endif
}
uint peak=simd_max(uint(max(max(largest.x,largest.y),max(largest.z,largest.w))));
if(!lane) peaks[sg]=peak;
threadgroup_barrier(mem_flags::mem_threadgroup);
peak=simd_max(lane<W?peaks[lane]:0u);
float a=as_type<float>(min(peak,0x7f80u)<<16);
float scale=float(half(max(a*(1.f/127.f),0x1p-24f)));
bool invalid=as_type<uint>(scale)==0x7f800000u;
if(!tid) s[row]=invalid?as_type<float>(0x7fc00000u):scale;
#pragma clang loop unroll(full)
for(ushort i=0;i<P;++i) {
    const uint offset=tid+i*THREADS;
    if(offset>=K/4) continue;
#if KEEP
    float4 v=float4(values[i]);
#else
    float4 v=float4(src[offset]);
#endif
    float4 r=precise::divide(v,float4(scale));
    dst[offset]=invalid?half4(0.f):half4(clamp(rint(r),-127.f,127.f));
}
)oxatt",R"oxatt(#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define K 4096
#define THREADS 512
#define KEEP 1

inline bfloat4 ox_att_gate(bfloat4 a,bfloat4 b){
  bfloat4 r;
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[0]))); const bfloat sig=bfloat((a[0]<0)?y:1-y); r[0]=sig*b[0]; }
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[1]))); const bfloat sig=bfloat((a[1]<0)?y:1-y); r[1]=sig*b[1]; }
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[2]))); const bfloat sig=bfloat((a[2]<0)?y:1-y); r[2]=sig*b[2]; }
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[3]))); const bfloat sig=bfloat((a[3]<0)?y:1-y); r[3]=sig*b[3]; }
  return r;
}

inline bfloat4 ox_read(const device bfloat* x,uint row,uint vector,
                       uint stride_m,uint stride_h) {
  const uint offset=row*stride_m+(vector>>5)*stride_h+(vector&31)*4;
  return *(const device bfloat4*)(x+offset);
}
)oxatt",false,false);
      auto y=both(args,{{m,4096},{m,1},result.shape()},{float16,float32,bfloat16},
          {512,m,1},{512,1,1},{},std::nullopt,false,s);
      
      
      oxGateCodes->input=y[2];
      oxGateCodes->ready={y[0],y[1]};
      st.set_tensor(dst,std::move(y[2]));
      return;
    }

    static const auto kernel=::mlx::core::fast::metal_kernel("ox_gheads_t128w1q0",{"L","R"},{"O"},
          R"oxatt(const uint row=thread_position_in_grid.y;
const uint index=thread_position_in_grid.x;
((device bfloat4*)O)[row*1024+index]=ox_att_gate(ox_read(L,row,index,L_strides[1],L_strides[2]),
                  ox_read(R,row,index,R_strides[1],R_strides[2]));)oxatt",R"oxatt(#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline bfloat4 ox_att_gate(bfloat4 a,bfloat4 b){
  bfloat4 r;
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[0]))); const bfloat sig=bfloat((a[0]<0)?y:1-y); r[0]=sig*b[0]; }
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[1]))); const bfloat sig=bfloat((a[1]<0)?y:1-y); r[1]=sig*b[1]; }
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[2]))); const bfloat sig=bfloat((a[2]<0)?y:1-y); r[2]=sig*b[2]; }
  { const auto y=1/(1+metal::precise::exp(metal::abs(a[3]))); const bfloat sig=bfloat((a[3]<0)?y:1-y); r[3]=sig*b[3]; }
  return r;
}

inline bfloat4 ox_read(const device bfloat* x,uint row,uint vector,
                       uint stride_m,uint stride_h) {
  const uint offset=row*stride_m+(vector>>5)*stride_h+(vector&31)*4;
  return *(const device bfloat4*)(x+offset);
}
)oxatt",false,false);
    auto y=kernel(args,{result.shape()},{bfloat16},{1024,m,1},{128,1,1},{},std::nullopt,false,s);
    
    
    st.set_tensor(dst,std::move(y[0]));
  }
};

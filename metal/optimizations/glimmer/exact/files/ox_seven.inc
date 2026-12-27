inline void oxDraftSeven(const MLXProgram& prog,const IfNode& branch,size_t idx,
                   ExecutionState& st,StreamOrDevice s) {
  namespace mx=::mlx::core;
  if(idx!=745 || !ox::draft_counts)throw std::runtime_error("draft vocabulary");
  constexpr OxProjection p{70,56,202048,6656,189,164,176};
  const int width=p.n,k=p.k,c=ox::draft_counts->size(),rows=7*c;
  auto& chain=prog.instruction_chains.at(p.leaf);
  if(branch.then_chain_idx!=p.root || chain.size()!=2 || c<2 || c>16)
     throw std::runtime_error("invalid projection cohort");
  const auto& q=chain[0].get<MetalKernelNode>();
  const auto& a=chain[1].get<MetalKernelNode>();
  const auto& part=st.const_tensor_ref(Tid{p.x});
  if(part.shape()!=Shape{c,7,k})throw std::runtime_error("unexpected top rows");
  const array x=mx::reshape(part,{1,rows,k},s);
  const array w=st.const_tensor_ref(Tid{p.w});
  const array scale=st.const_tensor_ref(Tid{p.w+1});
  const array bias=st.const_tensor_ref(Tid{p.w+2});
  if(q.name!="packed_int4_linear_activation_codes_fp16" ||
      q.template_arg_values.size()!=2 || q.template_arg_values[0]!=k ||
      q.template_arg_values[1]!=1 || q.inputs.size()!=1 || q.inputs[0].idx!=p.x ||
      !q.header || !q.source || !a.header || !a.source ||
      a.inputs.size()!=5 || a.outputs.size()!=1 || a.outputs[0].idx!=p.out ||
      a.inputs[0].idx!=p.w || a.inputs[1].idx!=p.w+1 || a.inputs[2].idx!=p.w+2 ||
      a.name!="packed_8da4w_helion_n"+std::to_string(width)+"_k"+std::to_string(k)+"_m7_l0" ||
      x.shape()!=Shape{1,rows,k} || x.dtype()!=bfloat16 ||
      w.dtype()!=uint32 || scale.dtype()!=float16 || bias.dtype()!=float16 ||
      w.shape()!=Shape{width,k/8} || scale.shape()!=Shape{k/256,width} || bias.shape()!=scale.shape())
    throw std::runtime_error("unexpected C=1 projection contract");
  const std::string qname="ox_quant_"+std::to_string(k);
  auto qi=st.metal_kernels.find(qname);
  if(qi==st.metal_kernels.end())
    qi=st.metal_kernels.emplace(qname,mx::fast::metal_kernel(qname,q.input_names,q.output_names,
             *q.source,*q.header,true,false)).first;
  const std::vector<std::pair<std::string,mx::fast::TemplateArg>> args{{"K",k},{"DIVISOR",1}};
  auto quant=qi->second({x},{{rows,k},{rows,1}},{float16,float32},{256,rows,1},{256,1,1},
                         args,std::nullopt,false,s);
  const int groups=width/64;
  std::string name="ox_draft7_"+std::to_string(width)+"_"+std::to_string(k);
  auto it=st.metal_kernels.find(name);
  if(it==st.metal_kernels.end()){
    const char *body=nullptr;
    body=R"oxseven(constexpr uint fan=1;
const uint clients=threadgroups_per_grid.z;
const uint blocks=threadgroups_per_grid.x;
const uint linear=threadgroup_position_in_grid.z*blocks+threadgroup_position_in_grid.x;
const uint band=linear/(fan*clients)*fan;
const uint pitch=min(fan,blocks-band);
const uint local=linear-band*clients;
const uint owner=local/pitch;
const uint tile=band+local%pitch;
threadgroup float _frag_split[3584];
_helion_w4a8_fragq2_body(_helion_buffer<short>(w16), _helion_buffer<half>(sc), _helion_buffer<half>(off), _helion_buffer<half>(xq+owner*46592u), _helion_buffer<float>(s+owner*7u), _helion_buffer<bfloat>(out+owner*1414336u), uint3(tile,0,0), thread_index_in_simdgroup, simdgroup_index_in_threadgroup, _frag_split);
)oxseven";
    if(!body)throw std::runtime_error("unknown width");
    it=st.metal_kernels.emplace(name,mx::fast::metal_kernel(
        name,a.input_names,a.output_names,body,*a.header,true,false)).first;
  }
  auto result=it->second({w,scale,bias,quant[0],quant[1]},{{1,rows,width}},{bfloat16},
                         {4*groups,8,8*c},{4,8,8},{},std::nullopt,false,s);
  
  
  st.set_tensor(a.outputs[0],mx::reshape(result[0],{c,7,width},s));
}

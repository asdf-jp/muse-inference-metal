// Size caps and the fixed fingerprints guard only this optional path.
inline bool same_file(const std::filesystem::path& path,const std::string& wanted) {
  std::error_code ec;
  auto n=std::filesystem::file_size(path,ec);
  if(ec||!n||n>(32u<<20))return false;
  std::string data(size_t(n),'\0');
  std::ifstream in(path,std::ios::binary);
  if(!in.read(data.data(),n)||in.peek()!=EOF)return false;
  unsigned char out[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.data(),CC_LONG(n),out);
  const char* hex="0123456789abcdef";
  std::string actual;
  for(auto byte:out){actual+=hex[byte>>4];actual+=hex[byte&15];}
  return actual==wanted;
}
inline bool supported(const std::filesystem::path& path) {
  std::error_code ec;
  if(!std::filesystem::is_directory(path,ec)||ec||
     std::filesystem::exists(path/"special_tokens_map.json",ec)||ec)return false;
  return same_file(path/"tokenizer.json","c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d") &&
      same_file(path/"tokenizer_config.json","69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f");
}
// The audited regex cannot consume LF and then a letter/digit in one match.
// No added token contains LF or consumes surrounding whitespace. No
// normalization, prefix insertion or inter-piece BPE. Do not split on an
// arbitrary byte offset, punctuation, whitespace run or special-token prefix.
inline bool after_lf(const std::string& s,size_t at){
  if(at==0 || at>=s.size() || s[at-1]!='\n')return false;
  const auto a=static_cast<unsigned char>(s[at]);
  if((a>='a'&&a<='z')||(a>='A'&&a<='Z')||(a>='0'&&a<='9'))return true;
  if(at+2>=s.size() || a<0xe3 || a>0xe9)return false;
  auto b=static_cast<unsigned char>(s[at+1]),c=static_cast<unsigned char>(s[at+2]);
  if((b&192)!=128||(c&192)!=128)return false;
  auto code=((a&15)<<12)|((b&63)<<6)|(c&63);
  return (code>=0x3041&&code<=0x3096)||(code>=0x30a1&&code<=0x30fa)||(code>=0x4e00&&code<=0x9fa5);
}

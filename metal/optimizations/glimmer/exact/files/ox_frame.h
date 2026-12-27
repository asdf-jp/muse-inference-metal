#pragma once
namespace ox {
enum class Purpose { Output, Unselected, Drain };
inline thread_local Purpose purpose=Purpose::Output;
struct Frame {
  Purpose saved;
  explicit Frame(Purpose p): saved(purpose) {purpose=p;}
  ~Frame(){purpose=saved;}
};
inline thread_local bool terminal=false;
struct Terminal {
  bool saved;
  explicit Terminal(bool active):saved(terminal) {terminal=active;}
  ~Terminal(){terminal=saved;}
};
} // namespace ox

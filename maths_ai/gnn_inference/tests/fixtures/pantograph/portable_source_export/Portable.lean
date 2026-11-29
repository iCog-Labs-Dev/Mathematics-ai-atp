import Init

namespace PortableFixture

def twice (n : Nat) : Nat := n + n
def carrier : Type := Nat

theorem certify_twice (n : carrier) : twice n = Nat.add n n := by
  rfl

end PortableFixture

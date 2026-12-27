import NoemaBridge.Basic

namespace NoemaBridge.Algebra

structure Monoid (α : Type) where
  mul : α → α → α
  one : α
  mul_assoc : ∀ a b c : α, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : α, mul one a = a
  mul_one : ∀ a : α, mul a one = a

structure Group (α : Type) extends Monoid α where
  inv : α → α
  inv_mul_cancel : ∀ a : α, mul (inv a) a = one
  mul_inv_cancel : ∀ a : α, mul a (inv a) = one

namespace Group

variable {α : Type} (G : Group α)

theorem left_cancel (a b c : α) (h : G.mul a b = G.mul a c) : b = c := by
  have h2 : G.mul (G.inv a) (G.mul a b) = G.mul (G.inv a) (G.mul a c) := by rw [h]
  rw [← G.mul_assoc, ← G.mul_assoc, G.inv_mul_cancel, G.one_mul, G.one_mul] at h2
  exact h2

theorem right_cancel (a b c : α) (h : G.mul b a = G.mul c a) : b = c := by
  have h2 : G.mul (G.mul b a) (G.inv a) = G.mul (G.mul c a) (G.inv a) := by rw [h]
  rw [G.mul_assoc, G.mul_assoc, G.mul_inv_cancel, G.mul_one, G.mul_one] at h2
  exact h2

theorem unique_identity (e : α) (h : ∀ x : α, G.mul e x = x) : e = G.one := by
  have h1 := h G.one
  rw [G.mul_one] at h1
  exact h1

theorem inv_inv (a : α) : G.inv (G.inv a) = a := by
  apply G.left_cancel (G.inv a)
  rw [G.inv_mul_cancel, G.mul_inv_cancel]

theorem inv_one : G.inv G.one = G.one := by
  apply G.left_cancel G.one
  rw [G.mul_inv_cancel, G.mul_one]

theorem inv_mul_rev (a b : α) : G.inv (G.mul a b) = G.mul (G.inv b) (G.inv a) := by
  apply G.left_cancel (G.mul a b)
  rw [G.mul_inv_cancel]
  rw [G.mul_assoc, ← G.mul_assoc b, G.mul_inv_cancel, G.one_mul, G.mul_inv_cancel]

end Group

structure MonoidHom {α β : Type} (M : Monoid α) (N : Monoid β) where
  toFun : α → β
  map_mul' : ∀ a b : α, toFun (M.mul a b) = N.mul (toFun a) (toFun b)
  map_one' : toFun M.one = N.one

def compHom {α β γ : Type} {M : Monoid α} {N : Monoid β} {P : Monoid γ}
    (g : MonoidHom N P) (f : MonoidHom M N) : MonoidHom M P where
  toFun := fun x => g.toFun (f.toFun x)
  map_mul' := by
    intro a b
    dsimp
    rw [f.map_mul', g.map_mul']
  map_one' := by
    dsimp
    rw [f.map_one', g.map_one']

def idHom {α : Type} (M : Monoid α) : MonoidHom M M where
  toFun := fun x => x
  map_mul' := by intro a b; rfl
  map_one' := by rfl

/- Finite integer minors: residue witnesses are one-way evidence.
   This does not formalize matrix rank or claim that zero residue proves
   a singular integer matrix. -/
def minor2 (a b c d : Int) : Int := a * d - b * c

def minor3 (a b c d e f g h i : Int) : Int :=
  a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

theorem nonzeroResidueSound (det p : Int) (h : det % p ≠ 0) : det ≠ 0 := by
  intro hz
  apply h
  simp [hz]

theorem modularMinor2Witness (a b c d p : Int)
    (h : minor2 a b c d % p ≠ 0) : minor2 a b c d ≠ 0 :=
  nonzeroResidueSound _ _ h

theorem modularMinor3Witness (a b c d e f g h i p : Int)
    (w : minor3 a b c d e f g h i % p ≠ 0) :
    minor3 a b c d e f g h i ≠ 0 :=
  nonzeroResidueSound _ _ w

theorem determinantThreeExample :
    minor3 (-1) (-1) (-1) (-1) 0 1 (-1) 1 0 = 3 := by decide

theorem zeroResidueNotZeroMinor :
    minor3 (-1) (-1) (-1) (-1) 0 1 (-1) 1 0 % 3 = 0 ∧
    minor3 (-1) (-1) (-1) (-1) 0 1 (-1) 1 0 ≠ 0 := by decide

theorem residueTwoCertifiesExample :
    minor3 (-1) (-1) (-1) (-1) 0 1 (-1) 1 0 ≠ 0 :=
  modularMinor3Witness (-1) (-1) (-1) (-1) 0 1 (-1) 1 0 2 (by decide)

/- A fixed odd-cycle obstruction is independent of any coloring heuristic.
   A proper two-color assignment of this five-cycle is impossible even
   though the graph contains no three-vertex clique. -/
theorem fiveCycleNotTwoColorable (a b c d e : Bool)
    (ab : a ≠ b) (bc : b ≠ c) (cd : c ≠ d)
    (de : d ≠ e) (ea : e ≠ a) : False := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;>
    first | exact ab rfl | exact bc rfl | exact cd rfl | exact de rfl | exact ea rfl

theorem fiveCycleThreeColorWitness :
    (0 : Nat) ≠ 1 ∧ (1 : Nat) ≠ 0 ∧ (0 : Nat) ≠ 1 ∧
    (1 : Nat) ≠ 2 ∧ (2 : Nat) ≠ 0 := by decide


/-- Edge indicator of one of the eight labeled simple graphs on three vertices. -/
def boolEdge (p : Bool) : Int := if p then 1 else 0

/-- Direct enumeration of the three possible two-edge spanning tree subsets. -/
def triangleTreeCount (ab ac bc : Bool) : Int :=
  boolEdge (ab && ac) + boolEdge (ab && bc) + boolEdge (ac && bc)

/-- Each of the three vertex-deleted Laplacian cofactors equals the explicit
    spanning tree count, including disconnected cases. This is a checked
    finite statement for three vertices, not a general matrix-tree theorem. -/
theorem triangleCofactors (ab ac bc : Bool) :
    minor2 (boolEdge ab + boolEdge bc) (-boolEdge bc)
      (-boolEdge bc) (boolEdge ac + boolEdge bc) = triangleTreeCount ab ac bc ∧
    minor2 (boolEdge ab + boolEdge ac) (-boolEdge ac)
      (-boolEdge ac) (boolEdge ac + boolEdge bc) = triangleTreeCount ab ac bc ∧
    minor2 (boolEdge ab + boolEdge ac) (-boolEdge ab)
      (-boolEdge ab) (boolEdge ab + boolEdge bc) = triangleTreeCount ab ac bc := by
  cases ab <;> cases ac <;> cases bc <;> decide

theorem triangleCompleteCount : triangleTreeCount true true true = 3 := by decide
theorem triangleDisconnectedCount : triangleTreeCount true false false = 0 := by decide

/-- Exact integer numerator of population covariance. The denominator is
    the square of the finite list length; the empty list has numerator zero
    but no defined population covariance. -/
def finiteCovarianceNumerator (rows : List (Int × Int)) : Int :=
  let n := Int.ofNat rows.length
  let sx := rows.foldl (fun acc x => acc + x.1) 0
  let sy := rows.foldl (fun acc x => acc + x.2) 0
  let sxy := rows.foldl (fun acc x => acc + x.1 * x.2) 0
  n * sxy - sx * sy

/-- Labelled four-bit control, with every one of the sixteen assignments.
    Conditioning filters by the exact total instead of independent draws. -/
def fourBitAssignments : List (Bool × Bool × Bool × Bool) :=
  [(false, false, false, false), (true, false, false, false), (false, true, false, false), (true, true, false, false),
   (false, false, true, false), (true, false, true, false), (false, true, true, false), (true, true, true, false),
   (false, false, false, true), (true, false, false, true), (false, true, false, true), (true, true, false, true),
   (false, false, true, true), (true, false, true, true), (false, true, true, true), (true, true, true, true)]

def overlappingPairRows (rows : List (Bool × Bool × Bool × Bool)) : List (Int × Int) :=
  rows.map fun (a,b,c,d) =>
    (boolEdge a + boolEdge b + boolEdge c, boolEdge b + boolEdge c + boolEdge d)

def fixedFourRows (k : Int) : List (Bool × Bool × Bool × Bool) :=
  fourBitAssignments.filter fun (a,b,c,d) =>
    boolEdge a + boolEdge b + boolEdge c + boolEdge d == k

/-- A concrete checked reversal: the two sets overlap in two labels, but
    conditional covariance is negative (-3/36) rather than positive (128/256).
    This is a finite four-label theorem, not a formal general sampling law. -/
theorem fixedTwoOverlapReversesCovariance :
    fourBitAssignments.length = 16 ∧
    (fixedFourRows 2).length = 6 ∧
    finiteCovarianceNumerator (overlappingPairRows fourBitAssignments) = 128 ∧
    finiteCovarianceNumerator (overlappingPairRows (fixedFourRows 2)) = -3 := by decide

theorem fixedEndpointMomentsDegenerate :
    finiteCovarianceNumerator (overlappingPairRows (fixedFourRows 0)) = 0 ∧
    finiteCovarianceNumerator (overlappingPairRows (fixedFourRows 4)) = 0 := by decide



/-- Raw integer power sums for a deliberately finite mathematical witness. -/
def finiteMomentPower (x : Int) : Nat → Int
  | 0 => 1
  | k + 1 => x * finiteMomentPower x k

def finitePowerSum (xs : List Int) (k : Nat) : Int :=
  xs.foldl (fun acc x => acc + finiteMomentPower x k) 0

def momentPairA : List Int := [-3,-3,0,0]
def momentPairB : List Int := [-3,-2,-2,1]
def momentTripleA : List Int := [-3,-1,-1,0,0,2]
def momentTripleB : List Int := [-2,-2,-2,1,1,1]

/-- Equal length, sum and squared sum do not identify a finite multiset.
    These ordered witnesses have different third power sums. -/
theorem twoMomentsDoNotIdentifyOrderedSample :
    momentPairA.length = momentPairB.length ∧
    finitePowerSum momentPairA 1 = finitePowerSum momentPairB 1 ∧
    finitePowerSum momentPairA 2 = finitePowerSum momentPairB 2 ∧
    finitePowerSum momentPairA 3 ≠ finitePowerSum momentPairB 3 ∧
    momentPairA ≠ momentPairB := by decide

/-- Even adding the third raw moment is not sufficient in general.
    The fourth sum separates these two explicit six-observation witnesses.
    No universal four-moment uniqueness claim is made. -/
theorem threeMomentsDoNotIdentifyOrderedSample :
    momentTripleA.length = momentTripleB.length ∧
    finitePowerSum momentTripleA 1 = finitePowerSum momentTripleB 1 ∧
    finitePowerSum momentTripleA 2 = finitePowerSum momentTripleB 2 ∧
    finitePowerSum momentTripleA 3 = finitePowerSum momentTripleB 3 ∧
    finitePowerSum momentTripleA 4 ≠ finitePowerSum momentTripleB 4 ∧
    momentTripleA ≠ momentTripleB := by decide

/-- Multiply a descending coefficient vector by (t - x), using a
    separate direct recursive polynomial recurrence. -/
def finiteRootStepTail (x previous : Int) : List Int → List Int
  | [] => [-(x * previous)]
  | c :: cs => (c - x * previous) :: finiteRootStepTail x c cs

def finiteRootStep (cs : List Int) (x : Int) : List Int :=
  match cs with
  | [] => []
  | c :: rest => c :: finiteRootStepTail x c rest

def finiteRootPolynomial (xs : List Int) : List Int :=
  xs.foldl finiteRootStep [1]

def fourMomentFiveRootA : List Int := [-9,-5,-1,7,8]
def fourMomentFiveRootB : List Int := [-8,-7,1,5,9]

/-- Five distinct observations suffice for a four-power-sum collision.
    Both exact root polynomials have the same nonconstant coefficients,
    and opposite nonzero constants. This finite theorem is stronger than
    a mere difference in the fifth sum and makes no noisy-data claim. -/
theorem fourMomentFiveRootConstantCollision :
    fourMomentFiveRootA.length = 5 ∧
    fourMomentFiveRootB.length = 5 ∧
    finitePowerSum fourMomentFiveRootA 1 = finitePowerSum fourMomentFiveRootB 1 ∧
    finitePowerSum fourMomentFiveRootA 2 = finitePowerSum fourMomentFiveRootB 2 ∧
    finitePowerSum fourMomentFiveRootA 3 = finitePowerSum fourMomentFiveRootB 3 ∧
    finitePowerSum fourMomentFiveRootA 4 = finitePowerSum fourMomentFiveRootB 4 ∧
    finiteRootPolynomial fourMomentFiveRootA = [1,0,-110,0,2629,2520] ∧
    finiteRootPolynomial fourMomentFiveRootB = [1,0,-110,0,2629,-2520] ∧
    finitePowerSum fourMomentFiveRootA 5 = -12600 ∧
    finitePowerSum fourMomentFiveRootB 5 = 12600 := by decide

/-- The first omitted Newton identity gives the exact constant difference
    for this witness, rather than a rounded estimate. -/
theorem fourMomentFiveRootOmittedIdentity :
    finitePowerSum fourMomentFiveRootB 5 - finitePowerSum fourMomentFiveRootA 5 =
      (5 : Int) * (2520 - (-2520)) := by decide

/-- Sum of nonnegative finite parts, independent of enumeration order. -/
def partitionWeight : List Nat → Nat
  | [] => 0
  | x :: xs => x + partitionWeight xs

/-- An elementary binary carry preserves weight in any list context.
    This is a universal local invariant, not a proof of the whole bijection. -/
theorem partitionCarryPreservesWeight (leftParts rightParts : List Nat) (a : Nat) :
    partitionWeight (leftParts ++ (a :: a :: rightParts)) =
      partitionWeight (leftParts ++ ((a + a) :: rightParts)) := by
  induction leftParts with
  | nil => simp [partitionWeight, Nat.add_assoc]
  | cons x xs ih =>
    exact congrArg (fun weight => x + weight) ih

/-- Each elementary carry removes exactly one part. -/
theorem partitionCarryReducesLength (leftParts rightParts : List Nat) (a : Nat) :
    (leftParts ++ (a :: a :: rightParts)).length =
      (leftParts ++ ((a + a) :: rightParts)).length + 1 := by
  induction leftParts with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, List.length_cons]
    rw [ih]

/-- Largest observed carry reduction at weights up through 35: 34 ones
    can be represented by two distinct parts (2 and 32). -/
theorem partitionThirtyFourExample :
    partitionWeight (List.replicate 34 1) = partitionWeight [2,32] ∧
    (List.replicate 34 (1 : Nat)).length = [2,32].length + 32 := by decide


/-- Ascending finite polynomial multiplication by direct shifted sums. -/
def finiteAddCoefficients : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: finiteAddCoefficients xs ys

def finiteMultiplyCoefficients : List Int → List Int → List Int
  | [], _ => []
  | a :: rest, bs =>
    finiteAddCoefficients (bs.map (fun b => a*b))
      (if rest.isEmpty then [] else 0 :: finiteMultiplyCoefficients rest bs)

/-- Two increasing positive sequences have a convolution with a strict
    local valley: unimodality alone cannot guarantee a unimodal product.
    The two input triples also fail the log-concavity inequality. -/
theorem finiteIncreasingConvolutionValley :
    (1 : Int) ≤ 1 ∧ (1 : Int) ≤ 2 ∧ (1 : Int) ≤ 3 ∧
    finiteMultiplyCoefficients [1,1,2] [1,1,3] = [1,2,6,5,6] ∧
    (6 : Int) > 5 ∧ (5 : Int) < 6 ∧
    (1 : Int)*1 < 1*2 ∧ (1 : Int)*1 < 1*3 := by decide

/-- The same positive known coefficient prefix has two extensions with
    different adjacent log-concavity verdicts. No tail is inferred. -/
theorem finiteLogConcavityPrefixAmbiguity :
    ([1,2,3,4] : List Int).take 3 = ([1,2,3,5] : List Int).take 3 ∧
    (2 : Int)*2 ≥ 1*3 ∧ (3 : Int)*3 ≥ 2*4 ∧
    (3 : Int)*3 < 2*5 := by decide


/-- Count sign switches after removing zero coefficients. -/
def finiteVariationFrom (previous : Int) : List Int → Nat
  | [] => 0
  | x :: xs =>
    if x = 0 then finiteVariationFrom previous xs
    else (if previous = 0 then 0 else if previous < 0 then (if x < 0 then 0 else 1) else (if x < 0 then 1 else 0))
      + finiteVariationFrom x xs

def finiteSignVariation (xs : List Int) : Nat := finiteVariationFrom 0 xs

/-- Transforming (x+2)^2+1 on (-4,-1) by x=(-4-t)/(1+t)
    gives (t-2)^2+(t+1)^2. Two variations do not establish existence. -/
theorem finiteIntervalVariationRootlessWitness :
    finiteAddCoefficients (finiteMultiplyCoefficients [-2,1] [-2,1])
      (finiteMultiplyCoefficients [1,1] [1,1]) = [5,-2,2] ∧
    finiteSignVariation [5,-2,2] = 2 ∧
    finiteSignVariation [5,0,-2,0,2,0] = 2 := by decide

/-- Integer-domain positivity of the original witness by its sum of squares.
    This is not a formal theorem about arbitrary real polynomials. -/
theorem finiteRootlessIntegerQuadratic (x : Int) : 0 < (x+2)*(x+2)+1 := by
  by_cases h : 0 ≤ x+2
  · have hs : 0 ≤ (x+2)*(x+2) := Int.mul_nonneg h h
    omega
  · have hn : 0 ≤ -(x+2) := by omega
    have hs : 0 ≤ (-(x+2))*(-(x+2)) := Int.mul_nonneg hn hn
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hs
    omega

/-- Both half-interval transforms have no sign changes, so the upper
    variation bound can disappear upon subdivision. Scaling by 4 avoids
    the half-integer midpoint; no rounding is involved. -/
theorem finiteVariationSubdivisionWitness :
    finiteAddCoefficients (finiteMultiplyCoefficients [-4,-1] [-4,-1])
      (finiteMultiplyCoefficients [2,2] [2,2]) = [20,16,5] ∧
    finiteAddCoefficients (finiteMultiplyCoefficients [-1,2] [-1,2])
      (finiteMultiplyCoefficients [2,2] [2,2]) = [5,4,8] ∧
    finiteSignVariation [20,16,5] = 0 ∧
    finiteSignVariation [5,4,8] = 0 ∧
    finiteSignVariation [5,-2,2] = 2 := by decide



/-- Moving one integer unit from a to b conserves their sum. -/
theorem finiteUnitTransferMass (a b : Int) :
    (a-1) + (b+1) = a+b := by omega

/-- A genuine equalizing unit transfer strictly decreases the squared sum.
    The separation hypothesis is essential; adjacent entries merely swap. -/
theorem finiteUnitTransferSquareDrop (a b : Int) (h : b+2 ≤ a) :
    (a-1)*(a-1)+(b+1)*(b+1) < a*a+b*b := by
  simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_one, Int.one_mul]
  omega

/-- Exact finite sums of positive parts, over abstract integer samples. -/
def finiteHingeSum (t : Int) (xs : List Int) : Int :=
  (xs.map (fun x => max 0 (x-t))).foldl (· + ·) 0

def finiteSquareSum (xs : List Int) : Int :=
  (xs.map (fun x => x*x)).foldl (· + ·) 0

/-- Same mass and same squared mass, but opposite hinge inequalities.
    This refutes inference of dominance from those two observations. -/
theorem finiteEqualSquaresHingeCrossing :
    ([0,3,3] : List Int).foldl (· + ·) 0 =
      ([1,1,4] : List Int).foldl (· + ·) 0 ∧
    finiteSquareSum [0,3,3] = finiteSquareSum [1,1,4] ∧
    finiteHingeSum 1 [0,3,3] > finiteHingeSum 1 [1,1,4] ∧
    finiteHingeSum 3 [0,3,3] < finiteHingeSum 3 [1,1,4] := by decide

/-- Even a strictly larger squared sum need not give dominance. -/
theorem finiteLargerSquaresHingeCrossing :
    finiteSquareSum [1,1,5] > finiteSquareSum [0,3,4] ∧
    finiteHingeSum 1 [1,1,5] < finiteHingeSum 1 [0,3,4] ∧
    finiteHingeSum 3 [1,1,5] > finiteHingeSum 3 [0,3,4] := by decide

/-- Altering a polynomial by a multiple of a factor vanishing at an
    observed point preserves its observed value, for arbitrary integers. -/
theorem finiteSampleVanishingPerturbation (base multiplier factor : Int)
    (h : factor = 0) : base + multiplier * factor = base := by
  simp [h]

/-- A quadratic and its degree-four perturbation agree on the four
    consecutive sample points but differ at the fifth. Scaling the
    integer expression by 24 avoids rational arithmetic. -/
def scaledQuadraticSample (x : Int) : Int := 12*x*x - 60*x + 24

def scaledPerturbedSample (x : Int) : Int :=
  scaledQuadraticSample x + x*(x-1)*(x-2)*(x-3)

theorem finiteSamplePrefixDoesNotDetermineTail :
    ([0,1,2,3] : List Int).map scaledQuadraticSample =
      ([0,1,2,3] : List Int).map scaledPerturbedSample ∧
    scaledQuadraticSample 4 = -24 ∧ scaledPerturbedSample 4 = 0 := by decide

/-- For six symbols, periods three and four force a single equality class.
    This proof works over any symbol type, not just a binary alphabet. -/
theorem periodThreeFourSix {α : Type} (a b c d e f : α)
    (h03 : a = d) (h14 : b = e) (h25 : c = f)
    (h04 : a = e) (h15 : b = f) :
    a = b ∧ b = c ∧ c = d ∧ d = e ∧ e = f := by
  have hab : a = b := h04.trans h14.symm
  have hbc : b = c := h15.trans h25.symm
  exact ⟨hab, hbc, (hab.trans hbc).symm.trans h03,
    h03.symm.trans h04, h14.symm.trans h15⟩

/-- One symbol shorter, the same period equalities allow a nonconstant
    word: 0,0,1,0,0. This is a concrete sharpness counterexample. -/
theorem periodThreeFourFiveCounterexample :
    ∃ a b c d e : Bool, a = d ∧ b = e ∧ a = e ∧ a ≠ c := by
  exact ⟨false, false, true, false, false, rfl, rfl, rfl, by decide⟩

/-- At length eight, periods four and six force period two, not period
    one: even and odd symbol classes each become connected. -/
theorem periodFourSixEight {α : Type} (a b c d e f g h : α)
    (h04 : a = e) (h15 : b = f) (h26 : c = g) (h37 : d = h)
    (h06 : a = g) (h17 : b = h) :
    a = c ∧ b = d ∧ c = e ∧ d = f ∧ e = g ∧ f = h := by
  have hac : a = c := h06.trans h26.symm
  have hbd : b = d := h17.trans h37.symm
  exact ⟨hac, hbd, hac.symm.trans h04, hbd.symm.trans h15,
    h04.symm.trans h06, h15.symm.trans h17⟩

/-- The sum of a finite abstract integer-symbol string. -/
def symbolSum : List Int → Int
  | [] => 0
  | x :: xs => x + symbolSum xs

/-- Reflect all symbols in a suffix after a fixed first-crossing prefix. -/
def reflectSymbols : List Int → List Int
  | [] => []
  | x :: xs => -x :: reflectSymbols xs

theorem reflectSymbolsInvolutive (xs : List Int) :
    reflectSymbols (reflectSymbols xs) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [reflectSymbols, ih]

theorem reflectSymbolsSum (xs : List Int) :
    symbolSum (reflectSymbols xs) = -symbolSum xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [reflectSymbols, symbolSum, ih]
    omega

/-- With an unchanged crossing prefix of sum B, the reflected endpoint
    is 2B-S. This proves the algebraic endpoint mapping for any suffix;
    the first-crossing selection itself is an additional hypothesis. -/
theorem reflectedSuffixEndpoint (b : Int) (suffix : List Int) :
    b + symbolSum (reflectSymbols suffix) = 2*b - (b + symbolSum suffix) := by
  rw [reflectSymbolsSum]
  omega

/-- Reflection keeps the length; it therefore preserves the number of
    symbol assignments when restricted to a fixed crossing prefix. -/
theorem reflectSymbolsLength (xs : List Int) :
    (reflectSymbols xs).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [reflectSymbols, ih]


/-- The two-coordinate subset transform has coefficients f(empty),
    f(singleton)-f(empty) and the signed top interaction. -/
def subsetInteraction (empty left right both : Int) : Int :=
  both - left - right + empty

/-- Replaying the lower Boolean-lattice transform reconstructs the top
    coordinate exactly. This is an algebraic identity for arbitrary integers. -/
theorem subsetInteractionReplay (a b c d : Int) :
    a + (b-a) + (c-a) + subsetInteraction a b c d = d := by
  unfold subsetInteraction
  omega

/-- All nonnegative coefficients imply the four covering-edge inequalities
    for the two-coordinate lattice. -/
theorem nonnegativeSubsetCoefficientsMonotone (a b c d : Int)
    (hb : 0 ≤ b-a) (hc : 0 ≤ c-a) (hd : 0 ≤ subsetInteraction a b c d) :
    a ≤ b ∧ a ≤ c ∧ b ≤ d ∧ c ≤ d := by
  unfold subsetInteraction at hd
  exact ⟨by omega, by omega, by omega, by omega⟩

/-- The converse fails: the Boolean OR truth table is monotone but has
    signed top interaction -1. This is the smallest nontrivial witness. -/
theorem monotoneSubsetNegativeInteraction :
    (0 : Int) ≤ 1 ∧ (0 : Int) ≤ 1 ∧ (1 : Int) ≤ 1 ∧ (1 : Int) ≤ 1 ∧
      subsetInteraction 0 1 1 1 = -1 := by decide

/-- An adjacent rational pair of cross determinant one decomposes every
    candidate denominator into integer multiples of the endpoint denominators.
    This identity is exact over arbitrary signed coordinates. -/
theorem unitDeterminantDenominator (a b c d p q : Int)
    (h : b*c - a*d = 1) :
    q = b*(c*q-d*p) + d*(b*p-a*q) := by
  calc
    q = (b*c-a*d)*q := by rw [h, Int.one_mul]
    _ = b*(c*q-d*p) + d*(b*p-a*q) := by
      simp only [Int.sub_mul, Int.mul_sub, Int.mul_assoc]
      rw [Int.mul_left_comm b d p, Int.mul_left_comm a d q]
      omega

/-- A bounded denominator cannot be a sum of both positive endpoint
    denominators, even before any larger positive contributions. -/
theorem denominatorSumExclusion (b d n extra : Int)
    (h : n < b+d) (he : 0 ≤ extra) : n < b+d+extra := by omega


/-- Strict pair inversion count for a finite abstract integer word. -/
def headInversions (x : Int) : List Int → Nat
  | [] => 0
  | y :: ys => (if y < x then 1 else 0) + headInversions x ys

def strictInversionCount : List Int → Nat
  | [] => 0
  | x :: xs => headInversions x xs + strictInversionCount xs

/-- Any unchanged preceding symbol sees the same number of smaller
    suffix symbols after an adjacent exchange. -/
theorem headInversionsAdjacentSwap (x a b : Int) (pre tail : List Int) :
    headInversions x (pre.append (a :: b :: tail)) =
      headInversions x (pre.append (b :: a :: tail)) := by
  induction pre with
  | nil =>
    simp only [List.append, headInversions]
    omega
  | cons y ys ih =>
    simp only [List.append, headInversions]
    rw [ih]

/-- Swapping adjacent increasing distinct symbols adds exactly one
    strict inversion, independent of the symbols before and after.
    This algebraic lemma is the parity-changing step of the pairing
    argument; it does not formalize the full multiset enumeration. -/
theorem adjacentSwapAddsOne (a b : Int) (h : a < b) (pre tail : List Int) :
    strictInversionCount (pre.append (a :: b :: tail)) + 1 =
      strictInversionCount (pre.append (b :: a :: tail)) := by
  induction pre with
  | nil =>
    have hba : ¬ b < a := by omega
    simp only [List.append, strictInversionCount, headInversions,
      h, hba, if_true, if_false]
    omega
  | cons x xs ih =>
    simp only [List.append, strictInversionCount]
    rw [headInversionsAdjacentSwap x a b xs tail]
    omega


/-- Reflection across the endpoints of a finite interval of positions. -/
def mirrorPosition (n i : Nat) : Nat := n - 1 - i

/-- A position in the interval stays in the interval under reflection. -/
theorem mirrorPositionBound (n i : Nat) (h : i < n) :
    mirrorPosition n i < n := by
  unfold mirrorPosition
  omega

/-- Applying the same reflection twice returns the original position. -/
theorem mirrorPositionInvolutive (n i : Nat) (h : i < n) :
    mirrorPosition n (mirrorPosition n i) = i := by
  unfold mirrorPosition
  omega

/-- The fixed-point equation is exactly the midpoint equation.
    This is a local reflection-cycle fact, not the full Burnside formula. -/
theorem mirrorPositionFixed (n i : Nat) (h : i < n) :
    mirrorPosition n i = i ↔ 2*i+1 = n := by
  unfold mirrorPosition
  omega

theorem mirrorEvenNoFixed (m i : Nat) (h : i < 2*m) :
    mirrorPosition (2*m) i ≠ i := by
  unfold mirrorPosition
  omega

theorem mirrorOddUniqueFixed (m i : Nat) (h : i < 2*m+1) :
    mirrorPosition (2*m+1) i = i ↔ i = m := by
  unfold mirrorPosition
  omega

end NoemaBridge.Algebra

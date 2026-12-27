import NoemaBridge.StableMergeCross

namespace NoemaBridge.StableMerge

private def wordsFrom : Nat → Nat → List (List Nat)
  | 0, _ => [[]]
  | Nat.succ k, lower =>
      (List.range 3).foldr (fun key tail =>
        if lower ≤ key then
          ((wordsFrom k key).map (fun xs => key :: xs)) ++ tail
        else tail) []

private def corpusWords : List (List Nat) :=
  (List.range 6).foldr (fun n tail => wordsFrom n 0 ++ tail) []

private def tagged : Nat → List Nat → List Item
  | _, [] => []
  | offset, key :: keys => (key, offset) :: tagged (offset+1) keys

/-- Literal stable reference: collect every item by key, in original
    left-then-right order, independent of the merge recursion. -/
private def literalMerge (xs ys : List Item) : List Item :=
  (List.range 3).foldr
    (fun key tail => ((xs ++ ys).filter (fun item => item.1 == key)) ++ tail) []

private def literalCross (xs ys : List Item) : Nat :=
  xs.foldl (fun sum x =>
    sum + ys.foldl (fun n y => n + (if y.1 < x.1 then 1 else 0)) 0) 0

private def pairCheck (left right : List Nat) : Bool :=
  let xs := tagged 0 left
  let ys := tagged 100 right
  let whole := xs ++ ys
  let merged := merge xs ys
  merged == literalMerge xs ys &&
  mergeCross xs ys == literalCross xs ys &&
  (List.range 3).all (fun key =>
    fiber key merged == whole.filter (fun item => item.1 == key)) &&
  (List.range (whole.length+2)).all (fun budget =>
    let result := mergeFuel budget xs ys
    result.length == whole.length &&
    whole.all (fun item => (result.filter (fun x => x == item)).length == 1))

/-- Independently enumerate the literal finite input population and verify
    both the stable labelled permutation and exact cross-pair count. -/
def checkStableMergeCorpus : IO Unit := do
  if corpusWords.length != 56 then
    throw (IO.userError "unexpected nondecreasing word population")
  if !(corpusWords.all (fun xs => corpusWords.all (fun ys => pairCheck xs ys))) then
    throw (IO.userError "stable merge finite corpus disagreement")
  let pairs := corpusWords.length * corpusWords.length
  let budgets := corpusWords.foldl (fun total xs =>
    total + corpusWords.foldl (fun count ys => count + xs.length + ys.length + 2) 0) 0
  if pairs != 3136 || budgets != 29792 then
    throw (IO.userError "finite corpus totals changed")
  IO.println "Stable merge corpus: 3136 literal pairs, 29792 fuel budgets, 9408 projections and exact cross counts passed"

#eval checkStableMergeCorpus

end NoemaBridge.StableMerge

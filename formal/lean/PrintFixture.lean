import Kws

/-!
`lake env lean --run PrintFixture.lean` prints the answers of the model of `kwspot::spot`
(`Kws/Kwspot.lean`, counting the wait as the code does) to the generated inputs of
`Kws/KwspotFixture.lean`. The output is `kwspot_fixture.txt`, which the unit test
`kwspot::tests::agrees_with_the_lean_model` compares with the code on the same inputs.
-/

open Kws.Kwspot

def main : IO Unit := do
  for l in Fixture.lines GapRule.countStays Fixture.seed Fixture.count do
    IO.println l

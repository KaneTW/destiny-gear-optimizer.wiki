# Preliminaries
* Power levels are non-negative integers, denoted `PL`. Differences between `PL` are denoted `ΔPL`
* Slots are a finite set of size 8, denoted `Slot`
* A gear set `gs : GS` is a mapping of slots to power levels `Slot -> PL` (nb: equivalent to `PL^8`). Its mean `g̅s̅ : PL` is the floor of the regular mean over all slots.
* An action `a : A` consists of a power gain function `pg : PL -> ΔPL` (taking a mean and returning a gain) and a reward probability mass function `pmf : Slot -> R`
* A policy `pi : A*` is a sequence of actions
* Naive character state: `S_naive = GS x P(A)` where P(A) is the power set of actions, denoting available actions. 

A Destiny gear reward works as follows:

Given a naive state `(gs, A)` and a chosen action `a in A`, a reward is a vector random variable `X` with `X ~ pmf_a` (usually discrete uniform). The new gear set is then `gs' = max(gs, g̅s̅ + X)` (elementwise) and the gain is `||gs' - gs||_1` (where `||.||_1` denotes the 1-norm). The new state is then `s' = (gs', A \ {a})`.

# State reduction
As is, the set spanned by `S_naive` is too big to be realistically manageable, we use several observations to reduce it.
## Action space reduction
* Each action has a probability mass function for its reward. By grouping them by PMF, we get the number of actions with the same PMF; we call that number arity. We can get an action state `SA_a` with `|SA_a| = arity of a`, and `SA = product(SA_a, a in A)`. This replaces A^n in the state.
## Gear set space reduction
* Consider that for the calculation of a power gain, only the mean (when approaching reward boundaries, e.g. 1046-1049 or 1058-1060) and the deviation of the mean (to determine whether a reward would be a gain) matters. If you can guarantee to always be within one reward regime (i.e. power gain is constant) then you don't need to store the mean at all.
* Furthermore, consider that in general, flattening your power level so that the mean deviation is non-negative is a reasonable option. This restricts the mean deviation to sum up to less than 8, giving a set of size around 6000. (sum of number of weak k-combinations of 8 from k=0 to 7). We denote this as `MSD = { d : ΔPL, sum d < 8 }`
## Mean space reduction
* We can also decompose the mean. Consider that for each reward regime there exists an interval where no possible power gain will push you into a different reward regime. This allows us to encode a mean as either an interval (within a reward regime) or a small integer (approaching a different reward regime).
* A reward regime transition occurs at `mean > boundary - max pg`. This gives us a set of size `max pg` (1 for the interval, `max pg - 1` for the transition) per boundary. For all regimes this just sums up.
  * e.g. a transition occurs at 1046, since tier 3 powerfuls give 1050 there (as opposed to 1051) and pinnacles gives 1051. Similarly, a transition occurs at 1059 since all pinnacles give 1060 there. 
* However, note that even means outside of the transition region can potentially be affected by it. Consider a mean of 1045 (outside of the transition region) that is pushed up to 1046 (inside the transition region). Ergo we need to check if there exists a policy that can potentially push us into the transition region. Upper bounds are a bit difficult to calculate; might have to do it empirically.
* We denote this as a sum type `M : Interval + PL`.
* Overall we denote our reduced state as `S = M x MSD x SA`. Expected sizes are in the few millions (which should be fairly manageable).

A gear reward in the reduced space works as follows:

Given a reduced state `s = (m, msd, sa)`, we choose a valid action from `a` from `sa` (with arity `>0`), calculate a power gain from `m` and `msd` as above, giving us `m'` and `msd'`, and acquire a new state `s' = (m', msd', sa')` with `sa'` having the arity of `a` reduced by 1.

# Limitations

We consider flattening a free action. This holds for Season of Arrivals in the pinnacle regime and for all seasons in the powerful regime if the player has sufficient resources. This is not always the case, and sometimes it's just as effective not to flatten.

We also don't consider multi-character optimization here. A multi-character extension would involve sharing part of the MSD in a rather complicated manner. It's conceivable that there exists an edge case where it's worth to swap to another character and then return to the original one, although rather unlikely.

# Stochastic dynamic programming
Let's formulate this as a stochastic dynamic problem: Let `V : S -> R` be our value function that assigns a value to each state, and `pi : S -> A` be a corresponding policy (also representable as `W : S -> (A, R)`, which we do internally).

Then:
`V(m, msd, sa) = max_{possible a in sa}( sum_{slot}( P(slot | a) * (reward(m, msd, slot) + V(m', msd', sa')` where `m', msd', sa'` is the state after acquiring a reward in `slot`. (and `pi` is just `argmax`; the combined version `W` takes both at once, avoiding recomputation)

Alternately, we can formulate this as
`V(m, msd, sa) = max_{possible a in sa}( E[reward; m, msd] + sum_{slot} P(slot|a) * V(m', msd', sa')`

SA forms a graded lattice structure. This means that V never interacts with a higher or equal rank, and backtracking is impossible. A single pass will always compute the optimal value, and allows for more efficient memoization.
# --- Coin flip: estimate P(H) ---
import random, math                      # import random for simulations, math for square root

trials = 10000                           # number of coin flips (simulation size)
# simulate coin flips: pick "H" or "T" at random, count how many are "H"
heads = sum(random.choice(("H","T")) == "H" for _ in range(trials))
p_hat = heads / trials                   # estimated probability of heads = count heads / total flips

# 95% confidence interval (normal approximation to binomial)
se = math.sqrt(p_hat * (1 - p_hat) / trials)   # standard error of the proportion
print(f"Coin flip => P(H)≈{p_hat:.4f}  95%CI=({p_hat-1.96*se:.4f},{p_hat+1.96*se:.4f})")

# --- Two dice: P(sum=7) ---
trials = 100000                          # number of dice roll simulations
sevens = 0                               # counter for how many times the sum equals 7
for _ in range(trials):                  # repeat simulation many times
    s = random.randint(1,6) + random.randint(1,6)   # roll 2 dice and add them
    if s == 7:                           # if the sum is 7
        sevens += 1                      # increase the counter
p7 = sevens / trials                     # estimated probability = count / total trials
print(f"Two dice => P(sum=7)≈{p7:.4f}  (theory = 6/36=0.1667)")

# --- Conditional probability example ---
# Problem: Draw 2 balls without replacement from an urn with 3 red (R) and 2 blue (B).
# Question: what is P(second ball is Red)?
# Theory: total red balls = 3 out of 5, so probability(second=R) = 3/5 = 0.6 (symmetry argument)

# Monte Carlo simulation:
import itertools, random                 # itertools unused here, random used for sampling
trials = 100000                          # number of experiments
reds_on_second = 0                       # counter for times the second ball is Red
for _ in range(trials):                  # repeat experiment many times
    urn = ["R","R","R","B","B"]          # urn composition: 3 reds, 2 blues
    draw = random.sample(urn, 2)         # randomly draw 2 balls without replacement
    if draw[1] == "R":                   # check if second ball is red
        reds_on_second += 1              # count it if true
# estimate probability as count / total trials
print(f"Urn => P(second=R)≈{reds_on_second/trials:.4f}  (theory = 0.6)")

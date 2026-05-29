import os
import re

agent_dir = "/Users/ishsitotombe/Desktop/evo/mvp_agents"
files = [f"hsi_mvp_{i:02d}_" for i in range(5, 14)]

for f in os.listdir(agent_dir):
    if not (f.startswith("hsi_mvp_") and f.endswith(".py")):
        continue
    num = int(f.split("_")[2])
    if num < 5 or num > 13:
        continue
        
    path = os.path.join(agent_dir, f)
    with open(path) as file:
        lines = file.readlines()
        
    train_start = -1
    for idx, line in enumerate(lines):
        if re.match(r'^\s*def (train|run_training)\b', line):
            train_start = idx
            break
            
    if train_start != -1:
        print(f"\n=== {f} ===")
        # Print up to 15 lines of the function
        for i in range(train_start, min(train_start + 20, len(lines))):
            print(f"{i+1:3d}: {lines[i]}", end="")
    else:
        print(f"No train func found in {f}")

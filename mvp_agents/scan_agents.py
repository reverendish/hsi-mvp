import os
import re

agent_dir = "/Users/ishsitotombe/Desktop/evo/mvp_agents"
files = sorted([f for f in os.listdir(agent_dir) if f.startswith("hsi_mvp_") and f.endswith(".py")])

print(f"Found {len(files)} agent files.")

for f in files:
    path = os.path.join(agent_dir, f)
    with open(path) as file:
        content = file.read()
    
    # Check if argparse is used
    has_argparse = "argparse" in content
    
    # Check main blocks
    main_block = ""
    main_match = re.search(r'if __name__ == "__main__":(.*)', content, re.DOTALL)
    if main_match:
        main_block = main_match.group(1).strip()
        main_lines = [line.strip() for line in main_block.split("\n") if line.strip()][:5]
        main_summary = " | ".join(main_lines)
    else:
        main_summary = "NO MAIN"
        
    # Check training function name
    train_func = "None"
    train_match = re.search(r'def (train|run_training)\b', content)
    if train_match:
        train_func = train_match.group(1)
        
    # Check where RAW_DATA is defined
    has_raw_data = "RAW_DATA" in content
    
    print(f"{f:35s} | arg:{has_argparse:5} | train_func:{train_func:12s} | RAW_DATA:{has_raw_data:5} | main:{main_summary[:60]}")

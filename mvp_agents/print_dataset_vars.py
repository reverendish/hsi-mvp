import os
import re

agent_dir = "/Users/ishsitotombe/Desktop/evo/mvp_agents"
files = sorted([f for f in os.listdir(agent_dir) if f.startswith("hsi_mvp_") and f.endswith(".py")])

for f in files:
    path = os.path.join(agent_dir, f)
    with open(path) as file:
        content = file.read()
    
    # Search for lists ending in _DATA = [ or RAW_DATA = [
    vars_found = re.findall(r'(\b\w*_DATA)\s*=', content)
    print(f"{f:35s} | dataset variables: {vars_found}")

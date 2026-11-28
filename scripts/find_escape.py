with open('notebooks/wrapped-phase-distributions.ipynb', 'r', encoding='utf-8') as f:
    content = f.read()

# Find lines with double-backslash escape issues
for i, line in enumerate(content.split('\n')):
    if chr(92) + chr(92) in line and 'pi' in line.lower():
        print(f'Line {i}: {repr(line[:120])}')

print(f'Total double-backslashes: {content.count(chr(92)*2)}')
# Find the actual error location
import json
try:
    json.loads(content)
except json.JSONDecodeError as e:
    print(f'Error at char {e.pos}: {content[max(0,e.pos-50):e.pos+50]}')

import json

def jsave(fn, js):
    with open(fn, 'w', encoding='utf-8') as f:
        json.dump(js, f, indent=4)

def jsaverows(fn, js):
    with open(fn, 'w', encoding='utf-8') as f:
        for row in js:
            json.dump(row, f)
            f.write('\n')

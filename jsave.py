import json

def jsave(fn, js):
    with open(fn, 'w', encoding='utf-8') as f:
        json.dump(js, f, indent=4)

def jsaverows(fn, js):
    with open(fn, 'w', encoding='utf-8') as f:
        for row in js:
            json.dump(row, f)
            f.write('\n')
    print('saved', fn, 'rows', len(js))

def jloadrows(fn):
    with open(fn, 'r', encoding='utf-8') as in_reader:
        return [json.loads(line) for line in in_reader]

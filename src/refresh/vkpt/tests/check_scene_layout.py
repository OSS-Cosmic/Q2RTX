#!/usr/bin/env python3
"""Checks that slang/Q2Scene.slang lays the renderer's buffers out as C does.

usage: check_scene_layout.py <scene_layout executable> <spirv-dis or -> <shader.spv | reflection.json>...

The executable prints the C offsets (scene_layout.c). The SPIR-V files are
shaders that import Q2Scene; a structure is checked in every file that has it,
and every structure the C side lists must turn up in at least one of them. The
.json files are slangc's reflection of the same shaders for Metal; the two kinds
are held to the same rule separately, since either backend can go wrong alone.
"""
import json
import re
import subprocess
import sys


def spirv_layout(text):
    names, members, offsets, strides = {}, {}, {}, {}
    structs, arrays, constants = {}, {}, {}
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r'OpName (%\S+) "(.*)"', line)
        if m:
            names[m.group(1)] = m.group(2)
            continue
        m = re.match(r'OpMemberName (%\S+) (\d+) "(.*)"', line)
        if m:
            members[(m.group(1), int(m.group(2)))] = m.group(3)
            continue
        m = re.match(r'OpMemberDecorate (%\S+) (\d+) Offset (\d+)', line)
        if m:
            offsets[(m.group(1), int(m.group(2)))] = int(m.group(3))
            continue
        m = re.match(r'OpDecorate (%\S+) ArrayStride (\d+)', line)
        if m:
            strides[m.group(1)] = int(m.group(2))
            continue
        m = re.match(r'(%\S+) = OpTypeStruct (.*)', line)
        if m:
            structs[m.group(1)] = m.group(2).split()
            continue
        m = re.match(r'(%\S+) = OpTypeArray (%\S+) (%\S+)', line)
        if m:
            arrays[m.group(1)] = (m.group(2), m.group(3))
            continue
        m = re.match(r'(%\S+) = OpTypeRuntimeArray (%\S+)', line)
        if m:
            arrays[m.group(1)] = (m.group(2), None)
            continue
        m = re.match(r'(%\S+) = OpConstant %\S+ (\d+)$', line)
        if m:
            constants[m.group(1)] = int(m.group(2))

    layout = {}  # struct name -> {member: (offset, bytes of the array or None)}
    sizes = {}   # struct name -> stride of an array of it
    for sid, types in structs.items():
        name = re.sub(r'_(natural|std140|std430|scalar)$', '', names.get(sid, ''))
        if not name:
            continue
        fields = {}
        for index, type_id in enumerate(types):
            member = members.get((sid, index))
            if member is None or (sid, index) not in offsets:
                continue
            span = None
            # slangc wraps an array member in a one-member structure.
            if type_id in structs and len(structs[type_id]) == 1:
                type_id = structs[type_id][0]
            if type_id in arrays and arrays[type_id][1] in constants and type_id in strides:
                span = constants[arrays[type_id][1]] * strides[type_id]
            fields[member] = (offsets[(sid, index)], span)
        if fields:
            layout.setdefault(name, []).append(fields)
    for aid, (element, _) in arrays.items():
        name = re.sub(r'_(natural|std140|std430|scalar)$', '', names.get(element, ''))
        if name and aid in strides:
            sizes[name] = strides[aid]
    return layout, sizes


def metal_layout(text):
    """The same two tables as spirv_layout, from slangc's reflection JSON."""
    layout, sizes = {}, {}

    def walk(node):
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        if node.get('kind') == 'struct' and 'fields' in node:
            fields = {}
            for field in node['fields']:
                binding = field.get('binding', {})
                if binding.get('kind') != 'uniform':
                    continue
                kind = field['type'].get('kind')
                fields[field['name']] = (binding['offset'], binding['size'] if kind == 'array' else None)
            if fields and fields not in layout.setdefault(node['name'], []):
                layout[node['name']].append(fields)
        if node.get('kind') == 'array' and node.get('elementType', {}).get('kind') == 'struct':
            if node.get('uniformStride'):
                sizes[node['elementType']['name']] = node['uniformStride']
        for value in node.values():
            walk(value)

    walk(json.loads(text))
    return layout, sizes


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    expected = subprocess.run([sys.argv[1]], check=True, capture_output=True, text=True).stdout
    shaders = []
    for path in sys.argv[3:]:
        if path.endswith('.json'):
            with open(path) as file:
                shaders.append((path, *metal_layout(file.read())))
            continue
        text = subprocess.run([sys.argv[2], path], check=True, capture_output=True, text=True).stdout
        shaders.append((path, *spirv_layout(text)))

    kinds = sorted({path.rsplit('.', 1)[-1] for path, _, _ in shaders})
    errors, checked, seen = [], 0, set()
    wanted = set()
    for line in expected.splitlines():
        parts = line.split()
        struct, member, value = parts[0], parts[1], int(parts[2])
        is_end = len(parts) > 3
        wanted.add(struct)
        for path, layout, sizes in shaders:
            if member == '@size':
                if struct in sizes:
                    checked += 1
                    if sizes[struct] != value:
                        errors.append(f'{path}: sizeof({struct}) is {sizes[struct]}, C has {value}')
                continue
            for fields in layout.get(struct, []):
                seen.add((struct, path.rsplit('.', 1)[-1]))
                if member not in fields:
                    errors.append(f'{path}: {struct}.{member} is missing')
                    continue
                offset, span = fields[member]
                if is_end:
                    if span is None:
                        errors.append(f'{path}: {struct}.{member} is not a sized array')
                        continue
                    offset += span
                checked += 1
                if offset != value:
                    what = 'ends at' if is_end else 'is at'
                    errors.append(f'{path}: {struct}.{member} {what} {offset}, C has {value}')
    for struct in sorted(wanted):
        for kind in kinds:
            if (struct, kind) not in seen:
                errors.append(f'{struct} is in none of the .{kind} files')
    for error in errors:
        print(error)
    print(f'scene_layout: {checked} offsets checked, {len(errors)} mismatch(es)')
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()

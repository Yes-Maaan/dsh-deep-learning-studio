"""实验项目标准 v1。只读项目声明及其有界引用，不加载项目代码。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys


INDEX = '实验项目.json'
KINDS = ('data', 'model', 'loss', 'optimizer', 'scheduler', 'trainer', 'evaluation')
LIMIT = 256 * 1024
MAX_TOTAL = 8 * 1024 * 1024
ID = re.compile(r'[\w][\w.-]{0,95}')


class Invalid(ValueError):
    pass


def require(condition, where, message):
    if not condition:
        raise Invalid(f'{where} · {message}')


def token(value, where):
    require(isinstance(value, str) and ID.fullmatch(value), where, '请填写 1 至 96 位标识，可用字母、数字、中文、下划线、点和连字符')
    return value


def sequence(value, where):
    require(isinstance(value, list), where, '应为数组')
    return value


def mapping(value, where):
    require(isinstance(value, dict), where, '应为对象')
    return value


def indexed(items, where, key='id'):
    result = {}
    for i, row in enumerate(sequence(items, where)):
        loc = f'{where}[{i}]'
        ident = token(mapping(row, loc).get(key), f'{loc}.{key}')
        require(ident not in result, loc, f'{key} 重复，请核对 {ident}')
        result[ident] = row
    return result


def strings(value, where):
    items = sequence(value, where)
    require(all(isinstance(x, str) and x.strip() for x in items) and len(set(items)) == len(items),
            where, '名称须非空且不重复')
    return items


def config_value(config, field, where):
    require(isinstance(field, str) and field, where, '请指定配置字段路径')
    for key in field.split('.'):
        require(isinstance(config, dict) and key in config, where, '原配置字段不存在，请核对来源')
        config = config[key]
    return config


def check_groups(groups, where):
    seen = set()
    for key, group in indexed(groups, where + '.groups', 'name').items():
        selector = group.get('selector')
        require(isinstance(selector, str) and selector and selector not in seen, where + '.' + key, '参数组选择规则为空或重复')
        seen.add(selector)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate key')
        result[key] = value
    return result


def check_json(value, depth=0):
    if depth > 32 or isinstance(value, float) and not math.isfinite(value):
        raise ValueError('invalid JSON')
    if isinstance(value, str):
        value.encode('utf-8')
    if isinstance(value, dict):
        for key, item in value.items():
            key.encode('utf-8')
            check_json(item, depth + 1)
    if isinstance(value, list):
        for item in value:
            check_json(item, depth + 1)


def is_link(info):
    return stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


class Reader:
    """References are always relative to the selected root, never the referring file."""

    def __init__(self, root):
        path = Path(root).absolute()
        require(not str(path).startswith(('\\\\', '//')), '项目根', '请选择本地目录')
        for parent in (*reversed(path.parents), path):
            require(not is_link(parent.lstat()), '项目根', '请直接选择实际项目目录，避开链接')
        self.root = path.resolve(strict=True)
        self.refs = set()
        self.cache = {}
        self.digests = {}
        self.total = 0

    def locate(self, name, where, extensions):
        require(isinstance(name, str) and len(name) <= 256 and not re.search(r'[\\:*?"<>|\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]', name),
                where, '请用项目内相对路径，以 / 分隔')
        parts = name.split('/')
        require(len(parts) <= 16 and all(p and not p.startswith(('.', ' ')) and not p.endswith(('.', ' '))
                and not re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])', p.split('.')[0].rstrip())
                for p in parts), where, '拒绝越界、隐藏路径或设备文件')
        require(Path(name).suffix.lower() in extensions, where, '只引用相应类型的小型说明、代码或配置，数据和权重请用资产标识')
        self.refs.add(name)
        require(len(self.refs) <= 128, where, '引用超过 128 份，请使用摘要')
        path = self.root
        try:
            for part in parts:
                path = path / part
                info = path.lstat()
                require(not is_link(info), where, '引用经过链接，请改用项目内普通文件')
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path.resolve(strict=True) == path,
                    where, '请使用项目内普通文件，避免链接')
            return path, info
        except OSError:
            raise Invalid(f'{where} · 引用文件不存在或不可读，请核对 {name}') from None

    def read(self, name, where, extensions):
        path, before = self.locate(name, where, extensions)
        if name not in self.digests:
            self.total += before.st_size
            require(before.st_size <= LIMIT and self.total <= MAX_TOTAL, where, '超过单份 256 KiB 或总计 8 MiB，请引用轻量摘要')
            with path.open('rb') as stream:
                require(os.path.samestat(before, os.fstat(stream.fileno())), where, '文件发生变化，请重查')
                data = stream.read(before.st_size + 1)
            require(len(data) == before.st_size, where, '文件大小发生变化，请重查')
            self.digests[name] = hashlib.sha256(data).hexdigest()
            return data

    def document(self, name, where):
        data = self.read(name, where, {'.json'})
        if data is not None:
            try:
                value = json.loads(data.decode('utf-8-sig'), object_pairs_hook=unique_object)
                check_json(value)
            except (ValueError, RecursionError):
                raise Invalid(f'{name} · 请检查 UTF-8 JSON、重复键、非有限数或嵌套深度') from None
            self.cache[name] = mapping(value, name)
        return self.cache[name]


class Inspection:
    def __init__(self, root):
        self.reader = Reader(root)
        self.notes = []
        self.report = {'status': 'static', 'notes': self.notes, 'components': [], 'profiles': [],
                       'arms': [], 'runs': [], 'evaluations': []}
        self.arms = {}

    def note(self, where, message):
        if len(self.notes) < 100:
            self.notes.append(f'{where} · {message}')
        else:
            self.report['notes_truncated'] = True

    def missing(self, row, fields, where):
        absent = [key for key in fields if row.get(key) in (None, '', [], {})]
        if absent:
            self.note(where, '待补充或说明不适用项 ' + '、'.join(absent))

    def component(self, ident, row):
        where = f'components.{ident}'
        kind = row.get('kind')
        require(kind in KINDS, where, '请核对组件 kind')
        self.missing(row, ('name', 'entry'), where)
        entry = mapping(row.get('entry', {}), where + '.entry')
        if 'external' in entry:
            require('file' not in entry and isinstance(entry['external'], str) and entry['external'].strip(), where, '请指定唯一外部实现')
            self.note(where, '外部实现未加载，请另核环境与版本')
        elif entry:
            self.reader.locate(entry.get('file'), where + '.entry.file', {'.py', '.sh', '.ps1', '.js', '.mjs'})
            self.missing(entry, ('symbol',), where + '.entry')
        refs = mapping(row.get('params_from', {}), where + '.params_from')
        require(not (refs.keys() & row.keys()), where, '参数已有来源，不能同时保存副本')
        item = {'id': ident, 'kind': kind}
        self.report['components'].append(item)
        if kind == 'data':
            if 'contract' in row:
                self.reader.document(row['contract'], where + '.contract')
            self.missing(row, ('product_id', 'version', 'axes', 'shape', 'split', 'units', 'mask', 'normalization'), where)
            if 'product_id' in row:
                item['product_id'] = token(row['product_id'], where + '.product_id')
            if 'version' in row:
                item['version'] = token(row['version'], where + '.version')
            if 'axes' in row and 'shape' in row:
                axes = strings(row['axes'], where + '.axes')
                shape = sequence(row['shape'], where + '.shape')
                require(len(axes) == len(shape) and all((type(x) is int and x >= 0) or
                        (isinstance(x, str) and x.strip()) for x in shape), where, '轴序与形状须逐维对应')
            for key in ('frames', 'samples'):
                if key in row:
                    require(type(row[key]) is int and row[key] >= 0, where, '帧数和样本数须为非负整数')
                    item[key] = row[key]
            if row.get('samples') == 0:
                self.note(where, '有效样本为 0，请核对窗口、划分、掩码和筛选。不能用帧数代替样本数')
        if kind == 'model':
            self.missing(row, ('inputs', 'outputs'), where)
            for side in ('inputs', 'outputs'):
                strings(row.get(side, []), where + '.' + side)
            paths = set()
            for path, slot in indexed(row.get('slots', []), where + '.slots', 'path').items():
                loc = where + '.slots.' + path
                aliases = strings(slot.get('shared_paths', []), loc + '.shared_paths')
                require(path not in aliases and not paths.intersection([path, *aliases]), loc, '实例路径与共享别名冲突')
                paths.update([path, *aliases])
                self.missing(slot, ('constructor', 'implementation', 'inputs', 'outputs'), loc)
                calls = slot.get('calls')
                require(calls is None or (type(calls) is int and calls >= 0), loc, '请核对调用次数')
                if aliases or (calls and calls > 1):
                    self.note(loc, '共享实例或重复调用，替换实例会影响其他位置，先核对改动范围')
                for side in ('inputs', 'outputs'):
                    strings(slot.get(side, []), loc + '.' + side)
                candidates = indexed(slot.get('candidates', []), loc + '.candidates')
                if not candidates:
                    self.note(loc, '暂无候选实现，需核对构造位置和候选接口')
                for key, candidate in candidates.items():
                    if any(not slot.get(k) or candidate.get(k) != slot[k] for k in ('inputs', 'outputs')):
                        self.note(loc + '.' + key, '候选端口缺失或不一致，不能直接替换')
                    elif any(k in slot and slot[k] != candidate.get(k) for k in ('layout', 'shape')):
                        self.note(loc + '.' + key, '候选轴布局或尺寸不符，不能直接替换')
                    else:
                        self.note(loc + '.' + key, '仅端口声明一致，需复核语义、权重、依赖与下游')
        if kind == 'loss':
            self.missing(row, ('terms',), where)
            for i, term in enumerate(sequence(row.get('terms', []), where + '.terms')):
                loc = f'{where}.terms[{i}]'
                self.missing(mapping(term, loc), ('output', 'target', 'reduction'), loc)
                if 'weights' in refs:
                    require('weight' not in term, loc, '已有原配置权重引用，请移除重复的 weight')
                else:
                    self.missing(term, ('weight',), loc)
        if kind == 'optimizer':
            if 'groups' not in refs:
                self.missing(row, ('groups',), where)
                check_groups(row.get('groups', []), where)
            self.note(where, '需从实际可训练参数核对分组遗漏、重复与冻结范围')

    def selection(self, parent, obj, where, config):
        selected = {**parent, **mapping(obj.get('select', {}), where + '.select')}
        for role, ident in selected.items():
            component = self.components.get(token(ident, where + '.select'))
            require(component and component['kind'] == role, where, '组件引用缺失或类别不符，请核对 ' + ident)
            for param, field in component.get('params_from', {}).items():
                if config is None:
                    self.note(where, f'{ident} 的原生参数需按原解析器核对')
                    break
                value = config_value(config, field, where + '.' + ident)
                if role == 'loss' and param == 'weights':
                    require(isinstance(value, list) and len(value) == len(component.get('terms', [])) and
                            all(type(w) in (float, int) for w in value), where, '损失权重须与各项逐一对应')
                if role == 'optimizer' and param == 'groups':
                    check_groups(value, where + '.' + ident)
        for key in ('data', 'model', 'loss', 'optimizer', 'trainer'):
            if key not in selected:
                self.note(where, f'{key} 尚未接入')
        if 'model' in selected and 'loss' in selected:
            outputs = self.components[selected['model']].get('outputs', [])
            for term in self.components[selected['loss']].get('terms', []):
                if outputs and term.get('output'):
                    require(term['output'] in outputs, where, '损失项引用了模型未声明的输出，请核对输出与目标绑定')
        return selected

    def config(self, name, where):
        self.reader.locate(name, where + '.config', {'.json', '.yaml', '.yml', '.toml'})
        if name.lower().endswith('.json'):
            return self.reader.document(name, where)
        self.reader.read(name, where, {'.yaml', '.yml', '.toml'})
        self.note(where, '原生配置仅核对位置与摘要，请复查原解析器的生效结果和覆盖顺序')
        return None

    def experiment(self, raw, index):
        loc = f'experiments[{index}]'
        row = mapping(raw, loc)
        if 'plan' in row:
            plan = self.reader.document(row['plan'], loc + '.plan')
            for k in row.keys() & plan.keys():
                require(row[k] == plan[k], loc, '索引与原计划冲突，请移除重复声明')
            row = {**plan, **row}
        experiment = token(row.get('experiment_id'), loc + '.experiment_id')
        status = row.get('registration')
        require(status in ('template', 'draft', 'prospective', 'retrospective', 'archived'), loc, '请明确计划登记状态')
        if status in ('template', 'draft'):
            self.note(loc, '模板或草案已排除，不计作正式实验')
            return
        revision = row.get('revision')
        require(type(revision) is int and revision > 0, loc, '计划 revision 须为正整数')
        where = f'{experiment}@{revision}'
        require(where not in self.experiments, where, '实验和版本重复')
        self.experiments.add(where)
        require(row.get('kind') in ('performance', 'diagnostic', 'infrastructure'), where, '请标明研究、诊断或资源检查用途')
        if 'data_contract' in row:
            self.reader.document(row['data_contract'], where + '.data_contract')
        if 'protocol_file' in row:
            self.reader.locate(row['protocol_file'], where + '.protocol_file', {'.json', '.md', '.yaml', '.toml', '.yml'})
        arms = indexed(row.get('arms'), where + '.arms', 'arm_id')
        require(arms, where, '请登记实验臂')
        if row['kind'] == 'performance':
            self.missing(row, ('control', 'gates', 'budget'), where)
            if not row.get('question') and not row.get('hypothesis'):
                self.note(where, '请明确研究问题或假设')
        control = row.get('control')
        require(control is None or isinstance(control, str) and control in arms, where, '对照臂引用不存在')
        configs = set()
        for ident, arm in arms.items():
            at = where + '/' + ident
            profile = arm.get('profile')
            original = arm.get('config')
            if profile is None and original:
                matches = [k for k, v in self.profiles.items() if v['config'] == original]
                require(len(matches) <= 1, at, '配置对应多个预设，请显式指定 profile')
                profile = matches[0] if matches else None
            if profile is not None:
                preset = self.profiles.get(token(profile, at))
                require(preset is not None, at, '预设不存在')
                require(original is None or original == preset['config'], at, '原配置与预设不一致')
                original = preset['config']
                require(row['kind'] != 'performance' or preset['purpose'] not in ('diagnostic', 'benchmark'), at,
                        '诊断或测速预设不能作为效果对照，请核对计划用途')
                parent = preset.get('select', {})
                config = self.reader.cache.get(original)
            else:
                config = self.config(original, at)
                parent = {}
            if original in configs:
                self.note(at, '多臂共用配置，启动层须按计划版本和 arm_id 区分，不能按路径取首项')
            configs.add(original)
            selected = self.selection(parent, arm, at, config)
            overrides = sequence(arm.get('cli_overrides', []), at + '.cli_overrides')
            require(all(isinstance(s, str) for s in overrides), at, '命令行覆盖应为有序字符串列表')
            if overrides:
                self.note(at, '有命令行覆盖，请核对实际参数及生效次序')
            if 'resolved' in arm:
                evidence = self.reader.document(arm['resolved'], at + '.resolved')
                require(evidence.get('config_sha256') == self.reader.digests[original] and
                        evidence.get('cli_overrides') == overrides and evidence.get('arm_id') == ident and
                        evidence.get('experiment_id') == experiment and type(evidence.get('revision')) is int and
                        evidence['revision'] == revision,
                        at, '解析摘要与原配置、覆盖或实验臂不符，请重新核验来源')
                self.missing(evidence, ('resolver', 'values'), at + '.resolved')
            item = dict(experiment_id=experiment, revision=revision, arm_id=ident, kind=row['kind'],
                        config=original, profile=profile, select=selected)
            self.arms[experiment, revision, ident] = item
            if status == 'prospective':
                self.report['arms'].append(item)
        if control:
            base = self.arms[experiment, revision, control]
            for ident, arm in arms.items():
                if ident == control:
                    continue
                item = self.arms[experiment, revision, ident]
                diff = [key for key in KINDS if item['select'].get(key) != base['select'].get(key)]
                if item['config'] != base['config']:
                    diff.append('config')
                if arm.get('cli_overrides', []) != arms[control].get('cli_overrides', []):
                    diff.append('cli_overrides')
                item['differences'] = diff
                if 'changes' in arm:
                    require(set(strings(arm['changes'], where + '.changes')) == set(diff), where + '/' + ident, '实际声明差异与 changes 不符，请核对控制变量')
                else:
                    self.note(where + '/' + ident, '请登记相对对照的允许差异 changes')

    def records(self, records):
        runs = indexed(records.get('runs', []), 'records.runs', 'run_id')
        self.report['simulated'] = records.get('simulated', False)
        require(type(self.report['simulated']) is bool, 'records.simulated', '应为布尔值')
        for ident, run in runs.items():
            where = 'runs.' + ident
            exp = token(run.get('experiment_id'), where)
            arm = token(run.get('arm_id'), where)
            revision = run.get('revision')
            require(type(revision) is int and (exp, revision, arm) in self.arms, where, '运行未关联到指定版本的实验臂')
            self.missing(run, ('seed', 'commit', 'freeze', 'effective_config'), where)
            if run.get('commit') is not None:
                require(isinstance(run['commit'], str) and re.fullmatch('[a-f0-9]{40}(?:[a-f0-9]{24})?', run['commit']), where, '请登记完整提交号，未知时留空')
            if 'seed' in run:
                require(run['seed'] is None or type(run['seed']) is int, where, '种子须为整数或未知')
            for key in ('freeze', 'effective_config'):
                if run.get(key) is not None:
                    evidence = self.reader.document(run[key], where + '.' + key)
                    for field in ('run_id', 'experiment_id', 'revision', 'arm_id', 'commit', 'seed'):
                        if field in evidence and run.get(field) is not None:
                            require(type(evidence[field]) is type(run[field]) and evidence[field] == run[field],
                                    where, f'{key} 的 {field} 不符，请核对证据归属')
                    require(not evidence.get('simulated') or self.report['simulated'], where, '模拟证据须显式标记 simulated')
                    if key == 'effective_config' and 'run_id' not in evidence:
                        self.note(where, '生效配置缺少 run_id，需另核来源')
            self.report['runs'].append({k: run[k] for k in ('run_id', 'experiment_id', 'revision', 'arm_id', 'seed', 'commit', 'freeze', 'effective_config') if k in run})
        for ident, ev in indexed(records.get('evaluations', []), 'records.evaluations', 'eval_id').items():
            run_id = token(ev.get('run_id'), 'evaluations.' + ident)
            require(run_id in runs, 'evaluations.' + ident, '评价引用的运行不存在')
            self.report['evaluations'].append(dict(eval_id=ident, run_id=run_id))

    def inspect(self):
        doc = self.reader.document(INDEX, INDEX)
        require(type(doc.get('schema_version')) is int and doc['schema_version'] == 1, INDEX, '只支持 schema_version 1，请核对版本')
        self.report['project_id'] = token(doc.get('project_id'), 'project_id')
        self.components = indexed(doc.get('components'), 'components')
        for ident, row in self.components.items():
            self.component(ident, row)
        self.profiles = indexed(doc.get('profiles'), 'profiles')
        for ident, row in self.profiles.items():
            loc = 'profiles.' + ident
            require(row.get('purpose') in ('baseline', 'diagnostic', 'benchmark', 'training', 'evaluation'), loc, '请核对预设用途')
            config = self.config(row.get('config'), loc)
            selected = self.selection({}, row, loc, config)
            for role, field in mapping(row.get('bindings', {}), loc + '.bindings').items():
                require(role in selected and isinstance(field, str) and field, loc, '请核对已选组件及配置字段来源')
                value = config_value(config, field, loc + '.bindings')
                require(value == selected[role], loc, '原配置与组件选择冲突，请复核 bindings')
            self.report['profiles'].append(dict(id=ident, purpose=row['purpose'], config=row['config'], select=selected))
        self.experiments = set()
        for i, row in enumerate(sequence(doc.get('experiments'), 'experiments')):
            self.experiment(row, i)
        self.records(mapping(doc.get('records', {}), 'records'))
        configs = {row['config'] for row in self.profiles.values()} | {row['config'] for row in self.arms.values()}
        for run in self.report['runs']:
            for key in ('freeze', 'effective_config'):
                require(run.get(key) not in configs, 'runs.' + run['run_id'], '运行证据与正式配置路径冲突，请分开引用')
        return self.report


def inspect_project(root):
    try:
        return Inspection(root).inspect()
    except Invalid as exc:
        return {'status': 'invalid', 'error': str(exc)}
    except OSError:
        return {'status': 'invalid', 'error': '项目根或文件不可读，请核对目录、权限和引用'}


def summary(report):
    if report['status'] != 'static':
        return '未通过 · ' + report['error']
    lines = [f"{report['project_id']} · 标准 v1 静态检查通过，未验证运行行为或数据内容"]
    if report['simulated']:
        lines.append('示例中的运行与评价均为模拟记录')
    for key, title in [('components', '组件'), ('profiles', '预设'), ('arms', '正式登记实验臂'),
                       ('runs', '运行'), ('evaluations', '评价')]:
        lines.append(f"{title} {len(report[key])}")
        for item in report[key][:24]:
            if key == 'components':
                line = f"{item['kind']} · {item['id']}"
                if 'product_id' in item:
                    line += f" · {item['product_id']}@{item.get('version', '?')} · 帧 {item.get('frames', '?')} / 样本 {item.get('samples', '?')}"
            elif key == 'profiles':
                line = f"{item['id']} · {item['purpose']} · {item['config']}"
            elif key == 'evaluations':
                line = f"{item['eval_id']} → {item['run_id']}"
            else:
                line = f"{item['experiment_id']}@{item['revision']}/{item['arm_id']}"
                if key == 'runs':
                    line = item['run_id'] + ' → ' + line
                else:
                    line += ' · ' + item['kind'] + ' · ' + item['config']
            if 'select' in item:
                line += ' · ' + ', '.join(f'{k}={v}' for k, v in item['select'].items())
            lines.append('  ' + line)
        if len(report[key]) > 24:
            lines.append('  仅列前 24 项，完整引用见 --json')
    lines.extend('待核对 · ' + note for note in report['notes'])
    if report.get('notes_truncated'):
        lines.append('仅列前 100 条提示，请分批核对')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', help='含实验项目索引的项目根目录')
    parser.add_argument('--json', action='store_true', help='输出机器可读的检查结果')
    args = parser.parse_args()
    report = inspect_project(args.root)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False) if args.json else summary(report))
    return 0 if report['status'] == 'static' else 2


if __name__ == '__main__':
    sys.exit(main())

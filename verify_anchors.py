# -*- coding: utf-8 -*-
"""校验 README 内部的目录锚点链接是否都能解析到实际标题。"""
import io
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else 'README.md'
md = io.open(path, encoding='utf-8').read()


def slug(title):
    """模拟 GitHub 的标题锚点生成规则。"""
    t = title.strip().lower()
    t = re.sub(r'[`*]', '', t)
    t = re.sub(r'[^\w\s\u4e00-\u9fff\- ]', '', t)
    return re.sub(r'\s+', '-', t).strip('-')


headings = re.findall(r'^(#{1,6})\s+(.+?)\s*$', md, re.M)
anchors = {}
for level, text in headings:
    a = slug(text)
    # GitHub 遇到同名标题会追加 -1、-2
    n = anchors.get(a, 0)
    anchors[a] = n + 1
    if n:
        anchors['%s-%d' % (a, n)] = 1

links = re.findall(r'\]\(#([^)]+)\)', md)
bad = [l for l in links if l not in anchors]

print('标题数      : %d' % len(headings))
print('目录锚点链接: %d' % len(links))
print('失效锚点    : %d' % len(bad))
for b in bad:
    print('   - ' + b)

# 反向检查：正文里有没有标题没进目录
toc = re.search(r'## 目录\n(.*?)\n---', md, re.S)
if toc:
    entries = re.findall(r'^\s*-\s*\[(.+?)\]\(#(.+?)\)', toc.group(1), re.M)
    listed = {e[1] for e in entries}
    print('\n目录条目数  : %d' % len(entries))
    missing = [a for a in anchors if a not in listed
               and a not in ('目录',) and not a.startswith('4-')
               and a not in listed]
    h2 = [slug(t) for lvl, t in headings if lvl == '##' and slug(t) != '目录']
    not_listed = [a for a in h2 if a not in listed]
    if not_listed:
        print('未进目录的二级标题:')
        for a in not_listed:
            print('   - ' + a)
    else:
        print('所有二级标题都在目录中')

sys.exit(1 if bad else 0)

# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""FoodOn (Dooley et al. 2018) as {class id: (label, synonyms, named parents)}, parsed from foodon.owl."""
import os, pickle, xml.etree.ElementTree as ET

NS = {'owl': 'http://www.w3.org/2002/07/owl#', 'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
      'rdfs': 'http://www.w3.org/2000/01/rdf-schema#', 'oio': 'http://www.geneontology.org/formats/oboInOwl#'}
A = lambda ns, t: '{%s}%s' % (NS[ns], t)
SYN = [A('oio', t) for t in ('hasExactSynonym', 'hasSynonym', 'hasRelatedSynonym', 'hasNarrowSynonym', 'hasBroadSynonym')]


def short(iri):
  return iri.rsplit('/', 1)[-1] if iri else None


def load(owl_path, cache=None):
  cache = cache or owl_path + '.pkl'
  if os.path.exists(cache):
    return pickle.load(open(cache, 'rb'))
  classes = {}
  for _, el in ET.iterparse(owl_path, events=('end',)):
    if el.tag != A('owl', 'Class') or not el.get(A('rdf', 'about')):
      continue
    cid = short(el.get(A('rdf', 'about')))
    label, syns, parents = None, [], set()
    for ch in el:
      if ch.tag == A('rdfs', 'label') and label is None:
        label = (ch.text or '').strip()
      elif ch.tag in SYN:
        syns.append(((ch.text or '').strip(), ch.tag.rsplit('}', 1)[1]))
      elif ch.tag == A('rdfs', 'subClassOf') and ch.get(A('rdf', 'resource')):
        parents.add(short(ch.get(A('rdf', 'resource'))))
      elif ch.tag == A('owl', 'equivalentClass'):       # named classes inside an intersection are parents too
        for d in ch.iter(A('rdf', 'Description')):
          if d.get(A('rdf', 'about')):
            parents.add(short(d.get(A('rdf', 'about'))))
    classes[cid] = (label, syns, parents)
    el.clear()
  pickle.dump(classes, open(cache, 'wb'))
  return classes


def ancestors(classes):
  memo = {}
  def anc(c, stack=()):
    if c in memo:
      return memo[c]
    out = set()
    for p in classes.get(c, (None, [], set()))[2]:
      if p in stack:
        continue
      out.add(p); out |= anc(p, stack + (c,))
    memo[c] = out
    return out
  return {c: anc(c) for c in classes}, anc

"""Draw the figure of the annotation effort study as a vector PDF.

Panels
  (a) Active annotation time per 100 words of source text for the paragraphs annotated from an LLM draft and
      from scratch; lines join the two paragraphs of a matched pair, diamonds show mean +/- SD.
  (b) Within-pair time ratio (draft / scratch), normalised by text length and by the number of triples that
      gpt-6-luna generated for the paragraph; geometric mean with 95% confidence interval.
  (c) For each of the 20 paragraphs, the share of the gpt-6-luna triples that are kept unchanged, changed or
      deleted when they are compared with the final graph.

Comparison of a generated graph with a final graph
  Triples are compared one by one. A blank node is identified by the statement that points to it and by its
  rdf:object values, so that an edit inside a blank node counts once instead of changing the whole node.
  Before comparing, an approximation of the pipeline's automated alignment is applied to the generated graph:
    - properties listed in in_ontovocabs/properties.csv are kept; other properties are mapped to a listed
      property whose label matches the camelCase name (optionally with or without a leading "is"), or through
      the relationship mapping of the paper (Table 1);
    - entities are mapped to entities of the final graph by local name, by the word sequence or word set of
      their label (abbreviations expanded, stop words dropped, simple singular), references by surname and year;
    - statements with an inverse property (in_ontovocabs/prop_mapping.csv) are turned around on both sides;
    - remaining entities with a similar label and a shared neighbour are treated as renamed.
  A generated triple without an exact match counts as changed when a final triple differs from it in only one of
  its three positions, otherwise as deleted; each final triple is used once, and type triples of two different
  subjects are not paired (they count as one deleted and one added triple).

Inputs (relative to the repository root)
  benchmarks/effort_study/annotation_log.csv  pair, condition (llm_draft or from_scratch), number of words and active
                                              annotation time of each study paragraph, in the order of annotation
  benchmarks/text_RDF_gs.json                 text and final graph of each paragraph; the 20 study paragraphs follow
                                              the 105 paragraphs of the benchmark, in the order of the log (checked
                                              against the number of words in the log)
  eval_graphs/RDF_LLMs_raw.json               gpt-6-luna output (matched to the paragraphs by text)
  in_ontovocabs/properties.csv, in_ontovocabs/prop_mapping.csv

Usage (from the repository root)
  python benchmarks/effort_study/effort_figure.py [--out PATH]
The format follows the extension of PATH; by default a vector PDF is written next to this script.
Requires rdflib, scipy and matplotlib.
"""
import argparse
import csv
import difflib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from rdflib import BNode, Graph, URIRef  # noqa: E402
from rdflib.namespace import DCTERMS, RDF, SKOS  # noqa: E402
from scipy import stats  # noqa: E402

SHE = "https://soilwise-he.github.io/soil-health#"
AGRONTOLOGY = "http://aims.fao.org/aos/agrontology#"
BIB = DCTERMS.BibliographicResource
MODEL = "gpt-6-luna"
FIRST_STUDY_ITEM = 105  # index of the first study paragraph in benchmarks/text_RDF_gs.json

# Relationship mapping of the paper (Table 1): natural-language relationship -> ontology property.
TABLE1 = {
    "agrontology:causes": ["leads to", "results in", "causes"],
    "obo:RO_0002212": ["reduces", "decreases", "declines"],
    "obo:RO_0002502": ["depends on", "relies on"],
    "schema:assesses": ["assesses", "estimates"],
    "sorelch:hasMedium": ["via", "through"],
    "agrontology:affects": ["affects", "influences", "impacts on", "impacts"],
    "obo:RO_0002552": ["harms", "impairs", "damages"],
    "she:alters": ["changes", "alters"],
    "agrontology:isCausedBy": ["is caused by", "due to", "caused by"],
    "schema:inSupportOf": ["supports", "underpins"],
}
STOP_WORDS = {"of", "the", "in", "and", "for", "to", "a", "an", "on", "by", "with", "at", "from"}


# ---------------------------------------------------------------- text helpers

def camel_to_words(name):
    """Split a camelCase or snake_case name into lower-case words."""
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").lower()


def squash(text):
    """Lower-case a string and drop everything except letters and digits."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def normalise_text(text):
    """Key used to match a paragraph text across files."""
    return re.sub(r"\W+", "", text).lower()


def singular(word):
    """Very simple singular form, enough to match 'soils' with 'soil'."""
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def label_tokens(text, abbreviations):
    """Content words of a label, with abbreviations expanded and stop words dropped."""
    out = []
    for word in re.findall(r"[a-z0-9₂]+", text.lower().replace("-", " ").replace("/", " ")):
        if word in abbreviations:
            out.extend(re.findall(r"[a-z0-9]+", abbreviations[word].lower().replace("-", " ")))
        else:
            out.append(word)
    return [singular(w) for w in out if w not in STOP_WORDS]


def local_name(uri):
    return str(uri).split("#")[-1].split("/")[-1]


# ---------------------------------------------------------------- graph helpers

def references(graph):
    """Bibliographic resources: typed as such, or used as the object of dcterms:source."""
    typed = set(graph.subjects(RDF.type, BIB))
    cited = {o for o in graph.objects(None, DCTERMS.source) if isinstance(o, URIRef)}
    return typed | cited


def entity_nodes(graph):
    """Soil-health entities (she: URIs that are not references)."""
    refs = references(graph)
    return {x for s, _, o in graph for x in (s, o) if isinstance(x, URIRef) and str(x).startswith(SHE) and x not in refs}


def label_text(graph, uri):
    """Preferred label, or the words of the local name if there is none."""
    for value in graph.objects(uri, SKOS.prefLabel):
        return str(value)
    return camel_to_words(local_name(uri))


def abbreviations_of(graph, text=None):
    """Abbreviation -> expansion, from hasAbbreviation/hasSymbol and from 'words (ABBR)' in the text."""
    found = {}
    for prop in (URIRef(AGRONTOLOGY + "hasAbbreviation"), URIRef(AGRONTOLOGY + "hasSymbol")):
        for subject, value in graph.subject_objects(prop):
            found[str(value).lower()] = label_text(graph, subject)
    if text:
        for full, short in re.findall(r"([A-Za-z][A-Za-z\- ]{3,60}?)\s\(([A-Z][A-Za-z0-9]{1,7})\)", text):
            capitals = len(re.findall(r"[A-Z]", short))
            found.setdefault(short.lower(), " ".join(full.split()[-max(capitals, 1):]))
    return found


def reference_key(uri):
    """Surname + year key, so that she:CotrufoEtAl2019 matches she:Cotrufo2019."""
    return re.sub(r"etal|and", "", local_name(uri).lower())


def statements(graph, rename=None):
    """Triples with blank nodes replaced by a signature (parent statement + rdf:object values)."""
    rename = rename or {}
    memo = {}

    def signature(node, depth=0):
        if isinstance(node, URIRef):
            return rename.get(node, node)
        if not isinstance(node, BNode):
            return node
        if node in memo:
            return memo[node]
        if depth > 6:
            return ("BN", "deep")
        parents = tuple(sorted((str(signature(s, depth + 1)), str(p)) for s, p in graph.subject_predicates(node)))
        objects = sorted(str(rename.get(o, o)) for o in graph.objects(node, RDF.object))
        if not objects:
            objects = sorted(f"{p}={rename.get(o, o)}" for p, o in graph.predicate_objects(node) if not isinstance(o, BNode))
        memo[node] = ("BN", parents, tuple(objects))
        return memo[node]

    return {(signature(s), p, signature(o)) for s, p, o in graph}


def typed_concepts(graph):
    concepts = {u for u in graph.subjects(RDF.type, SKOS.Concept) if isinstance(u, URIRef)}
    others = {u for u in graph.subjects(RDF.type, None)
              if isinstance(u, URIRef) and str(u).startswith(SHE) and (u, RDF.type, BIB) not in graph}
    return concepts | others


def neighbours(graph, uri):
    out = set()
    for p, o in graph.predicate_objects(uri):
        if p not in (RDF.type, SKOS.prefLabel) and not isinstance(o, BNode):
            out.add(("o", p, o))
    for s, p in graph.subject_predicates(uri):
        if not isinstance(s, BNode):
            out.add(("s", p, s))
    return out


def residual_renames(draft, final):
    """Pair concepts that exist only in one graph when their labels are similar (and share a neighbour)."""
    removed = sorted(typed_concepts(draft) - typed_concepts(final), key=str)
    added = sorted(typed_concepts(final) - typed_concepts(draft), key=str)
    candidates = []
    for x in removed:
        for y in added:
            similarity = difflib.SequenceMatcher(None, label_text(draft, x), label_text(final, y)).ratio()
            shared = len(neighbours(draft, x) & neighbours(final, y))
            if similarity >= 0.8 or (similarity >= 0.55 and shared >= 1):
                candidates.append((similarity + 0.05 * shared, x, y))
    mapping, used = {}, set()
    for _, x, y in sorted(candidates, key=lambda c: (-c[0], str(c[1]), str(c[2]))):
        if x not in mapping and y not in used:
            mapping[x] = y
            used.add(y)
    return mapping


def compare_graphs(draft, final, rename):
    """Kept, changed (one of the three positions replaced) and deleted draft triples; added final triples.

    Type triples are not paired across subjects: `X a skos:Concept` and `Y a skos:Concept` share only the class,
    so they count as one deleted and one added triple, not as one changed triple."""
    d_set, f_set = statements(draft, rename), statements(final)
    kept = d_set & f_set
    d_rest, f_rest = set(d_set - f_set), set(f_set - d_set)
    changed = []
    keys = (lambda t: (t[0], t[2]), lambda t: (t[0], t[1]), lambda t: (t[1], t[2]))
    for key in keys:
        subject_replaced = key is keys[2]
        index = defaultdict(list)
        for t in f_rest:
            index[key(t)].append(t)
        for t in sorted(d_rest, key=str):
            if subject_replaced and t[1] == RDF.type:
                continue
            matches = [u for u in index.get(key(t), []) if u in f_rest]
            if matches:
                u = sorted(matches, key=str)[0]
                changed.append((t, u))
                d_rest.discard(t)
                f_rest.discard(u)
    return {"draft": d_set, "final": f_set, "kept": kept, "changed": changed, "deleted": d_rest, "added": f_rest}


class Aligner:
    """Approximation of the pipeline's automated alignment of properties and entities."""

    def __init__(self, repo):
        rows = list(csv.DictReader(open(repo / "in_ontovocabs" / "properties.csv", encoding="utf-8-sig")))
        self.listed = {r["uri"] for r in rows}
        qnames = {r["prop"]: r["uri"] for r in rows}
        self.by_label = {}
        for r in rows:
            self.by_label.setdefault(squash(r["label"]), r["uri"])
        for qname, phrases in TABLE1.items():
            if qname in qnames:
                for phrase in phrases:
                    self.by_label.setdefault(squash(phrase), qnames[qname])
        self.inverse_to_canonical = {}
        for r in csv.DictReader(open(repo / "in_ontovocabs" / "prop_mapping.csv", encoding="utf-8-sig")):
            prop, inverse = URIRef(r["prop"].strip()), URIRef(r["inverse"].strip())
            if prop != inverse:
                self.inverse_to_canonical[inverse] = prop

    def property(self, prop):
        if str(prop) in self.listed:
            return prop
        words = camel_to_words(local_name(prop))
        for candidate in (words, words[3:] if words.startswith("is ") else "is " + words):
            uri = self.by_label.get(squash(candidate))
            if uri:
                return URIRef(uri)
        return prop

    def canonical(self, graph):
        """Turn statements with an inverse property around, so both graphs use one direction."""
        out = Graph()
        for s, p, o in graph:
            if p in self.inverse_to_canonical and isinstance(s, URIRef) and isinstance(o, URIRef):
                out.add((o, self.inverse_to_canonical[p], s))
            else:
                out.add((s, p, o))
        return out

    @staticmethod
    def entities(draft, final, abbreviations):
        final_nodes, draft_nodes = entity_nodes(final), entity_nodes(draft)
        index = defaultdict(set)
        for u in final_nodes:
            index[("local", squash(local_name(u)))].add(u)
            for text in [label_text(final, u)] + [str(v) for v in final.objects(u, SKOS.altLabel)]:
                tokens = label_tokens(text, abbreviations)
                index[("seq", " ".join(tokens))].add(u)
                index[("set", frozenset(tokens))].add(u)
        mapping = {}
        for u in draft_nodes - final_nodes:
            from_label = label_tokens(label_text(draft, u), abbreviations)
            from_name = label_tokens(camel_to_words(local_name(u)), abbreviations)
            for key in (("local", squash(local_name(u))), ("seq", " ".join(from_label)), ("seq", " ".join(from_name)),
                        ("set", frozenset(from_label)), ("set", frozenset(from_name))):
                hits = index.get(key)
                if hits and len(hits) == 1:
                    mapping[u] = next(iter(hits))
                    break
        final_refs = {reference_key(r): r for r in references(final)}
        for r in references(draft) - references(final):
            if reference_key(r) in final_refs:
                mapping[r] = final_refs[reference_key(r)]
        return mapping

    def align(self, draft, final, abbreviations):
        """Return the draft with entities and properties aligned to the final graph."""
        mapping = self.entities(draft, final, abbreviations)
        out = Graph()
        for s, p, o in draft:
            out.add((mapping.get(s, s), self.property(p), mapping.get(o, o)))
        return self.canonical(out)


def edit_shares(aligner, draft_ttl, paragraph):
    """Shares of the draft triples kept, changed and deleted against the paragraph's final graph."""
    final = aligner.canonical(Graph().parse(data=paragraph["rdf_graph_turtle"], format="turtle"))
    draft = aligner.canonical(Graph().parse(data=draft_ttl, format="turtle"))
    abbreviations = abbreviations_of(Graph().parse(data=paragraph["rdf_graph_turtle"], format="turtle"), paragraph["text"])
    aligned = aligner.align(draft, final, abbreviations)
    result = compare_graphs(aligned, final, residual_renames(aligned, final))
    n = len(result["draft"])
    return {"kept": len(result["kept"]) / n, "changed": len(result["changed"]) / n, "deleted": len(result["deleted"]) / n,
            "added": len(result["added"]) / len(result["final"])}


# ---------------------------------------------------------------- data

def load_study(repo):
    """Collect everything the figure needs.

    The annotation log gives the pair, condition, number of words and active time of each study paragraph, in the
    order of annotation. The paragraphs were appended to text_RDF_gs.json in that order, after the 105 paragraphs of
    the benchmark; each item must have the number of words that the log lists, so that a misplaced item stops the script."""
    log = sorted(csv.DictReader(open(repo / "benchmarks" / "effort_study" / "annotation_log.csv", encoding="utf-8")),
                 key=lambda row: int(row["step"]))
    dataset = json.load(open(repo / "benchmarks" / "text_RDF_gs.json", encoding="utf-8"))["dataset"]
    items = dataset[FIRST_STUDY_ITEM:FIRST_STUDY_ITEM + len(log)]
    if len(items) != len(log):
        raise SystemExit(f"text_RDF_gs.json has {len(items)} items from item {FIRST_STUDY_ITEM} on, the log {len(log)} paragraphs")
    paragraphs, seconds = {}, {}
    for index, (row, item) in enumerate(zip(log, items), start=FIRST_STUDY_ITEM):
        words = len(item["text"].split())
        if words != int(row["words"]):
            raise SystemExit(f"item {index} of text_RDF_gs.json has {words} words, the log {row['words']} for {row['id']}")
        paragraphs[row["id"]] = dict(pair=row["pair"], condition=row["condition"], words=words, text=item["text"],
                                     rdf_graph_turtle=item["rdf_graph_turtle"])
        minutes, secs = row["active_time_mm:ss"].split(":")
        seconds[row["id"]] = int(minutes) * 60 + float(secs)
    by_text = {normalise_text(m["text"]): pid for pid, m in paragraphs.items()}
    generated = {}
    for entry in json.load(open(repo / "eval_graphs" / "RDF_LLMs_raw.json", encoding="utf-8"))["generated_RDF"]:
        pid = by_text.get(normalise_text(entry["text"]))
        if pid and entry.get(MODEL, "").strip():
            generated[pid] = entry[MODEL]
    missing = sorted(set(paragraphs) - set(generated))
    if missing:
        raise SystemExit(f"no {MODEL} output for: {', '.join(missing)}")

    aligner = Aligner(repo)
    pairs = sorted({m["pair"] for m in paragraphs.values()})
    arm = {(m["pair"], m["condition"]): pid for pid, m in paragraphs.items()}
    per_paragraph = {}
    for pid, m in paragraphs.items():
        n_generated = len(Graph().parse(data=generated[pid], format="turtle"))
        per_paragraph[pid] = dict(minutes_per_100_words=seconds[pid] / 60 / m["words"] * 100,
                                  seconds_per_generated_triple=seconds[pid] / n_generated, generated_triples=n_generated,
                                  words=m["words"], **edit_shares(aligner, generated[pid], m))
    return {"pairs": pairs, "arm": arm, "paragraphs": per_paragraph}


def ratio_summary(ratios):
    """Geometric mean with 95% CI (t on the log ratios) and the number of pairs in which the draft was faster."""
    logs = [math.log(r) for r in ratios]
    se = statistics.stdev(logs) / math.sqrt(len(logs))
    t = stats.t.ppf(0.975, len(logs) - 1)
    mean = statistics.mean(logs)
    return {"gm": math.exp(mean), "lo": math.exp(mean - t * se), "hi": math.exp(mean + t * se),
            "faster": sum(r < 1 for r in ratios), "n": len(ratios)}


def summarise(data):
    pairs, arm, par = data["pairs"], data["arm"], data["paragraphs"]
    draft = [par[arm[p, "llm_draft"]] for p in pairs]
    scratch = [par[arm[p, "from_scratch"]] for p in pairs]
    data["ratio_words"] = [d["minutes_per_100_words"] / s["minutes_per_100_words"] for d, s in zip(draft, scratch)]
    data["ratio_generated"] = [d["seconds_per_generated_triple"] / s["seconds_per_generated_triple"] for d, s in zip(draft, scratch)]
    data["summary_words"] = ratio_summary(data["ratio_words"])
    data["summary_generated"] = ratio_summary(data["ratio_generated"])
    rows = []
    for p in pairs:
        for condition, tag in (("llm_draft", "D"), ("from_scratch", "S")):
            rows.append(dict(label=f"{p}-{tag}", **par[arm[p, condition]]))
    data["edit_rows"] = rows
    data["edit_mean_sd"] = {k: (statistics.mean([r[k] for r in rows]) * 100, statistics.stdev([r[k] for r in rows]) * 100)
                            for k in ("kept", "changed", "deleted", "added")}
    return data


def report(data):
    pairs, arm, par = data["pairs"], data["arm"], data["paragraphs"]
    for condition in ("llm_draft", "from_scratch"):
        values = [par[arm[p, condition]]["minutes_per_100_words"] for p in pairs]
        print(f"{condition:13} {statistics.mean(values):5.1f} +/- {statistics.stdev(values):4.1f} minutes per 100 words")
    for name, key in (("per 100 words", "summary_words"), (f"per {MODEL} triple", "summary_generated")):
        s = data[key]
        print(f"ratio {name:22} {s['gm']:.2f} (95% CI {s['lo']:.2f}-{s['hi']:.2f}), draft faster in {s['faster']}/{s['n']}")
    for k, (mean, sd) in data["edit_mean_sd"].items():
        base = "final" if k == "added" else MODEL
        print(f"{k:8} {mean:5.1f} +/- {sd:4.1f} % of {base} triples (mean over {len(data['edit_rows'])} paragraphs)")


# ---------------------------------------------------------------- figure

SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DRAFT, SCRATCH = "#2a78d6", "#eb6834"
KEPT, CHANGED, DELETED = "#1baf7a", "#eda100", "#e87ba4"
TEXT_ON = {KEPT: "#ffffff", CHANGED: "#0b0b0b", DELETED: "#ffffff"}
WIDTH, HEIGHT = 7.2, 5.45  # inches; fits the full text width of a two-column journal page


def draw_figure(data, out_path):
    plt.rcParams.update({
        "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42,
        "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "axes.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=100)
    points = fig.dpi / 72

    def axes_at(x, y, w, h):
        return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])

    def panel_title(ax, letter, text):
        ax.annotate(f"({letter})  {text}", xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7.8, color=INK, fontweight="bold")

    def keep_spines(ax, keep):
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(side in keep)

    def px_per_unit(ax):
        box = ax.get_window_extent()
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        return box.width / abs(x1 - x0), box.height / abs(y1 - y0)

    def segmented_bar(ax, y, height, parts, colours, round_ends=True, labels=None):
        """Horizontal bar from x=0 split into parts, with rounded outer ends and a 1 pt gap between parts."""
        px_x, px_y = px_per_unit(ax)
        radius = (height / 2) * px_y / px_x if round_ends else 3.0 * points / px_x
        clip = FancyBboxPatch((0, y - height / 2), sum(parts), height, boxstyle=f"round,pad=0,rounding_size={radius}",
                              mutation_aspect=px_x / px_y, transform=ax.transData, facecolor="none", edgecolor="none")
        ax.add_patch(clip)
        gap = 1.0 * points / px_x
        nonzero = [i for i, v in enumerate(parts) if v > 0]
        renderer = fig.canvas.get_renderer()
        x = 0
        for i, (value, colour) in enumerate(zip(parts, colours)):
            if value <= 0:
                continue
            x0 = x + (gap / 2 if i != nonzero[0] else 0)
            x1 = x + value - (gap / 2 if i != nonzero[-1] else 0)
            block = Rectangle((x0, y - height / 2), x1 - x0, height, facecolor=colour, edgecolor="none", linewidth=0)
            ax.add_patch(block)
            block.set_clip_path(clip)
            if labels and labels[i]:
                text = ax.text(x0 + 4 * points / px_x, y, labels[i], ha="left", va="center", fontsize=6.3, color=TEXT_ON[colour])
                width = text.get_window_extent(renderer).width
                if width + 8 * points > (x1 - x0) * px_x:
                    if width + 3 * points <= (x1 - x0) * px_x:
                        text.set_x((x0 + x1) / 2)  # a narrow segment keeps its label, centred
                        text.set_ha("center")
                    else:
                        text.remove()  # a label that does not fit is left out rather than clipped
            x += value

    def legend_row(ax, y, items):
        fig.canvas.draw()
        px_x, px_y = px_per_unit(ax)
        side = 6.5 * points
        x = 0.0
        for text, colour in items:
            ax.add_patch(Rectangle((x, y - side / px_y / 2), side / px_x, side / px_y, facecolor=colour, edgecolor="none", clip_on=False))
            label = ax.text(x + (side + 3 * points) / px_x, y, text, va="center", ha="left", fontsize=6.5, color=INK)
            fig.canvas.draw()
            x += (side + 3 * points + label.get_window_extent().width + 9 * points) / px_x

    pairs, arm, par = data["pairs"], data["arm"], data["paragraphs"]

    # (a) minutes per 100 words, paired
    ax = axes_at(0.55, 3.22, 2.9, 1.8)
    keep_spines(ax, ("left",))
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel("Minutes per 100 words of text")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["From draft", "From scratch"], color=INK)
    ax.tick_params(axis="x", length=0)
    for p, ratio in zip(pairs, data["ratio_words"]):
        a = par[arm[p, "llm_draft"]]["minutes_per_100_words"]
        b = par[arm[p, "from_scratch"]]["minutes_per_100_words"]
        slower = ratio > 1
        ax.plot([0, 1], [a, b], color=INK_2 if slower else BASELINE, linewidth=1.1 if slower else 0.9, zorder=2, solid_capstyle="round")
        if slower:
            ax.text(1.07, b, p, va="center", ha="left", fontsize=6.3, color=INK_2)
    for x, condition, colour in ((0, "llm_draft", DRAFT), (1, "from_scratch", SCRATCH)):
        values = [par[arm[p, condition]]["minutes_per_100_words"] for p in pairs]
        ax.scatter([x] * len(values), values, s=26, color=colour, edgecolor=SURFACE, linewidth=1.0, zorder=3)
        mx = -0.42 if x == 0 else 1.42
        mean, sd = statistics.mean(values), statistics.stdev(values)
        ax.plot([mx, mx], [mean - sd, mean + sd], color=colour, linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter([mx], [mean], s=34, marker="D", color=colour, edgecolor=SURFACE, linewidth=1.0, zorder=4)
        ax.text(mx + (-0.1 if x == 0 else 0.1), mean, f"{mean:.1f}\n± {sd:.1f}", ha="right" if x == 0 else "left", va="center",
                fontsize=6.3, color=INK, linespacing=1.1)
    s = data["summary_words"]
    ax.text(0.5, 28.6, f"Draft faster in {s['faster']} of {s['n']} pairs", ha="center", va="center", fontsize=6.5, color=INK_2)
    panel_title(ax, "a", "Annotation time in the study")

    # (b) time ratio within pairs
    ax = axes_at(0.55, 0.52, 2.9, 1.95)
    keep_spines(ax, ("bottom",))
    ax.set_xscale("log")
    ax.set_xlim(0.22, 2.4)
    ax.set_ylim(-0.7, 1.75)
    ax.set_xticks([0.25, 0.5, 1, 2])
    ax.set_xticklabels(["0.25", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axvline(1, color=BASELINE, linewidth=1.0, zorder=1)
    ax.set_yticks([])
    ax.set_xlabel("Time ratio within pair (from draft ÷ from scratch, log scale)")
    backing = dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none")
    rows = ((1.0, data["ratio_words"], data["summary_words"], "Per 100 words"),
            (0.0, data["ratio_generated"], data["summary_generated"], f"Per {MODEL} triple"))
    for y, ratios, s, name in rows:
        order = sorted(range(len(ratios)), key=lambda i: ratios[i])
        for rank, i in enumerate(order):
            ax.scatter([ratios[i]], [y + ((rank % 3) - 1) * 0.11], s=22, color=INK_2, edgecolor=SURFACE, linewidth=0.9, zorder=3, alpha=0.9)
        ax.plot([s["lo"], s["hi"]], [y - 0.36, y - 0.36], color=INK, linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter([s["gm"]], [y - 0.36], s=32, marker="D", color=INK, edgecolor=SURFACE, linewidth=1.0, zorder=4)
        ax.text(s["hi"] * 1.06, y - 0.36, f"{s['gm']:.2f} ({s['lo']:.2f}–{s['hi']:.2f})", va="center", ha="left", fontsize=6.3,
                color=INK, bbox=backing, zorder=5)
        ax.text(0.235, y + 0.33, f"{name}: draft faster in {s['faster']} of {s['n']} pairs", va="center", ha="left",
                fontsize=6.5, color=INK, bbox=backing, zorder=5)
    ax.text(0.9, 1.62, "← draft faster", ha="right", va="center", fontsize=6.3, color=MUTED)
    ax.text(1.11, 1.62, "draft slower →", ha="left", va="center", fontsize=6.3, color=MUTED)
    panel_title(ax, "b", "Time ratio within the ten pairs")

    # (c) generated triples kept / changed / deleted per paragraph
    ax = axes_at(4.25, 0.52, 2.8, 4.5)
    keep_spines(ax, ("bottom",))
    edit_rows = data["edit_rows"]
    ax.set_xlim(0, 100)
    ax.set_ylim(len(edit_rows) + 2.6, -0.7)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    fig.canvas.draw()
    for i, row in enumerate(edit_rows):
        y = i + 2.4
        segmented_bar(ax, y, 0.5, [row["kept"] * 100, row["changed"] * 100, row["deleted"] * 100], [KEPT, CHANGED, DELETED])
        ax.text(-1.5, y, row["label"], ha="right", va="center", fontsize=6.2, color=INK_2)
    means = data["edit_mean_sd"]
    shares = [means[k][0] for k in ("kept", "changed", "deleted")]
    segmented_bar(ax, 0.55, 1.0, [v * 100 / sum(shares) for v in shares], [KEPT, CHANGED, DELETED], round_ends=False,
                  labels=[f"{means[k][0]:.0f} ± {means[k][1]:.0f}%" for k in ("kept", "changed", "deleted")])
    ax.text(-1.5, 0.55, f"Mean ± SD\n(n = {len(edit_rows)})", ha="right", va="center", fontsize=6.2, color=INK, linespacing=1.05)
    panel_title(ax, "c", f"{MODEL} triples against the final graphs")
    legend_row(ax, -0.37, (("kept unchanged", KEPT), ("changed", CHANGED), ("deleted", DELETED)))

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    here = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description="Draw the figure of the annotation effort study.")
    parser.add_argument("--repo", type=Path, default=here.parents[2], help="repository root (default: inferred)")
    parser.add_argument("--out", type=Path, default=here.with_name("fig_effort_study.pdf"),
                        help="output file; the format follows the extension (default: vector PDF next to this script)")
    args = parser.parse_args()
    data = summarise(load_study(args.repo))
    report(data)
    draw_figure(data, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

# Soil Health Knowledge Graph

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Zenodo DOI](https://zenodo.org/badge/doi/10.5281/zenodo.14936019.svg)](https://doi.org/10.5281/zenodo.14936019)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/soilwise-he/soil-health-knowledge-graph)

<p>
<a href="http://oops.linkeddata.es">
<img src="https://oops.linkeddata.es/images/conformance/oops_free.png"
alt="free pitfalls were found" height="69.6" width="100" /></a>
</p>

## ✨ Abstract

Soil health is fundamental to environmental sustainability and food security, yet relevant knowledge remains fragmented across diverse sources, hindering its effective application. Knowledge graphs (KGs) offer a robust solution by integrating disparate information into a structured, semantically rich format. Addressing this need, this paper presents an ontology-compliant **soil health knowledge graph** (SHKG) derived from domain literature, and the semi-automated, human-in-the-loop pipeline developed to construct it. Our pipeline leverages **large language models** (LLMs) to accelerate knowledge extraction, while incorporating expert oversight to ensure ontological compliance and accuracy. The resulting KG integrates unstructured knowledge into **11,719 RDF triples** representing **2,017 entities**, including **1,785 soil-related concepts**. The KG's fidelity was confirmed by soil scientists through a validation process involving competency questions. We demonstrate the KG's primary use case as the backbone for a knowledge discovery system in soil science. The KG, supporting ontology, and the source code of the pipeline are available here.

---

## 📚 Knowledge Sources

This work draws on the following primary resources:

* **EEA (2023).** *Soil monitoring in Europe – Indicators and thresholds for soil health assessments*.  
* **EEA (2024).** *The state of soils in Europe – Fully evidenced, spatially organised assessment of the pressures driving soil degradation*.

---

## 🧩 Conceptual Model

The high‑level structure of the SHKG follows the conceptual model from the EEA 2023 report (Figure 1.1). We have RDF‑ized this model into our top-level schema:

![Conceptual Model (EEA 2023 report Figure 1.1)](imgs/conceptual_model_EEA.jpg)

* **RDF representation**: see [`top_level_KG.ttl`](top_level_KG.ttl)

---

## 📈 Overview of the soil health KG

Illustration of the high-level structure of the soil health KG:

![Soil Health KG overview](imgs/soil_health_KG.svg)

## 🛠️ Pipeline of KG Construction

We utilized a pipeline that incorporates LLMs for the extraction of relevant information from the source text, followed by post-processing and alignment with established ontologies:

![Workflow from soil health reports through GPT-5 extraction, human review, and knowledge graph validation](imgs/text2KG.svg)

**Figure 1. Construction and validation of the soil health knowledge graph.** Box colors identify scripts (blue), LLM calls (purple), manual prompt engineering (amber), knowledge engineers (green), and soil scientists (rose). Green and rose together indicate joint human work, with blue outlines where scripts assist.

---

## 📊 KG Evaluation

To assess the quality of LLM-generated RDF triples, we compare them against human-labeled gold standard triples using a comprehensive set of graph-matching metrics. The evaluation compares:

* **LLM-generated triples**: [`eval_graphs/RDF_LLMs_raw.json`](eval_graphs/RDF_LLMs_raw.json)
* **Gold standard triples**: [`benchmarks/text_RDF_gs.json`](benchmarks/text_RDF_gs.json)

### Evaluation Metrics

The metrics are implemented in [`eval_graphs/graph_matching.py`](eval_graphs/graph_matching.py) (BIGS in [`eval_graphs/bigs.py`](eval_graphs/bigs.py)) and used in the pipeline notebook [`KGC_pipeline.ipynb`](KGC_pipeline.ipynb):

| Metric | Description |
| ------ | ----------- |
| **Triple-Matching Precision** | Fraction of predicted triples that exactly match gold standard triples (case-insensitive) |
| **Triple-Matching Recall** | Fraction of gold standard triples that are correctly predicted |
| **Triple-Matching F1** | Harmonic mean of precision and recall for exact triple matches |
| **G-ROUGE** | Graph-level ROUGE score treating each edge as a sentence; measures n-gram overlap between predicted and gold graphs |
| **G-BLEU** | Graph-level BLEU score for evaluating the quality of generated triples using n-gram precision |
| **G-BERTScore** | Semantic similarity between predicted and gold edges using contextualized BERT embeddings with optimal bipartite matching |
| **Graph Edit Distance (GED)** | Minimum number of node/edge insertions, deletions, and substitutions needed to transform the predicted graph into the gold graph (normalized) |
| **BIGS** | Bidirectional Graph Similarity ([Lermanda et al., ESWC 2026](https://doi.org/10.1007/978-3-032-25156-5_2)), which needs no gold graph: it compares each graph, generated or gold, with its source paragraph. Coverage is the mean cosine distance from each source sentence to its closest verbalized triple; fidelity is the mean distance from each triple to its closest sentence (all-mpnet-base-v2 embeddings; lower is better) |

These metrics provide complementary views: exact matching (Precision/Recall/F1), surface-level similarity (ROUGE/BLEU), semantic similarity (BERTScore), structural similarity (GED), and alignment with the source text (BIGS).

---

## 📦 Repository Contents

```
.
├── LICENSE
├── README.md
├── requirements.txt                       # Python dependencies
├── KGC_pipeline.ipynb                     # Jupyter notebook demonstrating the full KG‑construction pipeline
├── scripts/
│   ├── uk2us.py                           # Utility script (UK ↔ US spelling normalizer)
│   ├── build_widoco.py                    # Builds the documentation site with WIDOCO
│   └── patch_widoco_property_entries.py   # WIDOCO rendering fixes, applied by build_widoco.py
├── .github/workflows/pages.yml            # Builds and publishes the documentation site
│
├── top_level_KG.ttl                       # High-level structure of the SHKG, derived from the conceptual model (RDF/Turtle)
├── soil_health_KG.ttl                     # Full Soil Health KG (RDF/Turtle)
├── soil_health_SKOS.ttl                   # SKOS version of SHKG for publishing on AgroPortal (RDF/Turtle)
├── shKG_metadata.ttl                      # Metadata describing the KG
├── bibliographic_resources_metadata.ttl   # Metadata of the cited publications, merged into the KG files (RDF/Turtle)
│
├── CQs_sparql_queries/                    # SPARQL queries translated from competency questions
├── ex_ontovocabs/                         # Linked external vocabularies & thesauri
├── in_ontovocabs/                         # Imported ontologies & schemas
│   ├── ontology.ttl                       # Ontology underpinning the SHKG, built from the CSV files (RDF/Turtle)
│   ├── classes.csv                        # Classes with URIs and labels
│   ├── properties.csv                     # Properties with URIs and labels
│   └── prop_mapping.csv                   # Pairs of inverse properties, used to add inverse triples
├── kg_validation/                         # Raw KG validation results
├── benchmarks/
│   ├── text_RDF_gs.json                   # Text-to-RDF gold standard benchmark
│   ├── CQs_SPARQL_ea.json                 # Competency question, SPARQL query, and expected answer dataset for KG validation
│   └── effort_study/                      # Annotation effort study (from scratch vs. from an LLM draft)
│       ├── annotation_log.csv             # Active annotation time per paragraph
│       ├── effort_study_annotations.json  # Study paragraphs with their final graphs and the gpt-6-luna graphs
│       └── effort_figure.py               # Draws the figure of the effort study
├── eval_graphs/
│   ├── graph_matching.py                  # Graph matching metrics (P/R/F1, ROUGE, BLEU, BERTScore, GED)
│   ├── bigs.py                            # Bidirectional Graph Similarity (BIGS) metric
│   └── RDF_LLMs_raw.json                  # Raw LLM-generated RDF triples for evaluation
└── imgs/                                  # Figures shown in this README
```

---

## 🚀 Quick Start

1. **Clone** this repository

   ```bash
   git clone https://github.com/soilwise-he/soil-health-knowledge-graph.git
   cd soil-health-knowledge-graph
   ```

2. **Install** dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. **Explore the KG**

   * Load the main graph in Python or any RDF tool:

     ```python
     from rdflib import Graph
     g = Graph().parse("soil_health_KG.ttl", format="turtle")
     print(len(g), "triples loaded")
     ```

   * Run example SPARQL queries in `CQs_sparql_queries/` or via the public endpoint at:
     [https://sparql.soilwise.wetransform.eu/sparql/](https://sparql.soilwise.wetransform.eu/sparql/)

4. **Run the pipeline**
   Open and run `KGC_pipeline.ipynb` to see:

   * LLM‑driven triple generation (via GPT‑5 prompts)
   * Turtle syntax check & repair
   * Ontology alignment, entity normalization & relation disambiguation
   * KG enrichment (invertible relations, external vocabularies)
   * KG evaluation (triple-matching P/R/F1, G-ROUGE, G-BLEU, G-BERTScore, GED, BIGS)
   * KG validation (by competency questions)

---

## 🔗 Resource Availability

* **Interactive Browser**: [https://soilwise-he.github.io/soil-health-knowledge-graph/](https://soilwise-he.github.io/soil-health-knowledge-graph/) (the [legacy site](https://soilwise-he.github.io/soil-health/) redirects here, preserving term fragments)
* **SPARQL Endpoint**:  [https://sparql.soilwise.wetransform.eu/sparql/](https://sparql.soilwise.wetransform.eu/sparql/)
* **Searchable Vocabulary Browser**:  [https://voc.soilwise-he.containers.wur.nl/](https://voc.soilwise-he.containers.wur.nl/)
* **AgroPortal Instance**:  [https://agroportal.lirmm.fr/ontologies/SHKG](https://agroportal.lirmm.fr/ontologies/SHKG)

---

## Build and publish the documentation

The `.github/workflows/pages.yml` workflow builds documentation from
`soil_health_SKOS.ttl`, which includes the complete SHKG ontology, using
WIDOCO 1.4.25 and publishes it from this repository. It runs on relevant pushes
to `main`, pull requests (build only), and manual dispatch. No external
`widoco-action` repository or `gh-pages` branch is required.

For a local build, install Java 17 and Python 3.10 or newer. No additional
Python packages are required:

```sh
python scripts/build_widoco.py
python -m http.server 8000 --directory build/site
```

Open `http://localhost:8000/`. The builder downloads a checksum-verified WIDOCO
JAR into `.cache/widoco/`, applies the two rendering fixes in
`scripts/patch_widoco_property_entries.py`, and runs WIDOCO. These fixes restore
missing property entries and point five datatype targets to official documentation.
Use `--java PATH` for an existing Java executable or `--jar PATH` for the original
WIDOCO 1.4.25 JDK 17 JAR.

Edit `WIDOCO_PROPERTIES` near the top of `scripts/build_widoco.py` to update
the website metadata, including the version and dates. Each build writes these
settings to the ignored `build/widoco.properties` file for WIDOCO to read.
Pushing changes to the builder on `main` triggers the documentation workflow.

The generated site is in `build/site/`, with an unchanged copy of `index-en.html`
as `index.html`; the build log is `build/widoco.log`. RDF downloads use WIDOCO's
own serializations, whose current OWL conversion omits some general RDF
statements. The complete source graph remains in `soil_health_SKOS.ttl`.

To publish, set this repository's **Settings → Pages → Source** to **GitHub
Actions**, then push a relevant change to `main` or run the workflow manually.
The `soilwise-he/soil-health` repository only publishes redirects for legacy
browser paths, query strings, and term fragments;
GitHub Pages does not provide server-side HTTP redirects for RDF clients.
This hosting migration does not change the RDF namespace. A future w3id
registration should target the new documentation URL and its RDF downloads.

---

## 🔗 Imported Ontologies & Schemas

To ensure our soil health KG aligns with recognized standards, we incorporate a variety of well-established ontologies and schemes.

* [SKOS Core](https://www.w3.org/2009/08/skos-reference/skos.html)
* [Dublin Core](https://www.dublincore.org/specifications/dublin-core/)
* [RDF Schema](https://www.w3.org/TR/rdf-schema/)
* [Agrontology](https://aims.fao.org/aos/agrontology)
* [Semanticscience Integrated Ontology (SIO)](https://sio.semanticscience.org/)
* [Open Biological and Biomedical Ontology (OBO)](https://obofoundry.org/)
* [QUDT](https://qudt.org/)
* [Ontology of Units of Measure (OM)](http://www.ontology-of-units-of-measure.org/resource/om-2/)
* [PROV-O](https://www.w3.org/TR/prov-o/)
* [Schema.org](https://schema.org/)
* [SWEET ontology](http://sweetontology.net/)
* [Wikidata](https://www.wikidata.org/)
* [Biolink Model](https://biolink.github.io/biolink-model/)
* [Allotrope Foundation Ontology](https://www.allotrope.org/ontologies)
* [REPRODUCE-ME Ontology](https://w3id.org/reproduceme)
* [BioAssay Ontology (BAO)](http://bioassayontology.org/)
* [Time Ontology](https://www.w3.org/TR/owl-time/)

The KG leverages **19 classes** and **205 properties** drawn from above ontologies to formally define the types of entities and their relationships. All 19 classes come from existing ontologies, while **45** of the 205 properties are defined by us and the rest come from existing ontologies.

## 🔗 Linked Vocabularies & Thesauri

The KG is enriched by interlinking to controlled vocabularies and thesauri in the field of soil science to align with standard terminologies.

* [AGROVOC](http://aims.fao.org/aos/agrovoc)
* [ISO 11074:2025](https://data.geoscience.earth/ncl/ISO11074v2025)
* [GloSIS ontology](https://glosis-ld.github.io/glosis/)
* [INRAE Thesaurus](http://opendata.inrae.fr/thesaurusINRAE/)
* [GEMET Thesaurus](https://www.eionet.europa.eu/gemet/)

---

## 💡 Usecases

1. **Semantic Backbone** for a broader SoilWise knowledge repository; see the SoilWise instance at [https://voc.soilwise-he.containers.wur.nl/](https://voc.soilwise-he.containers.wur.nl/).
2. **Natural‑language Question Answering** over the KG via NL → SPARQL
3. **Benchmark** for text2KG: converting scientific text → ontology‑compliant RDF

---

## 🗣️ Feedback

* **Concept-specific comments**  
  To leave comments on any individual concept, visit the [Soilwise HE Data and Knowledge hub](https://voc.soilwise-he.containers.wur.nl/), search for your concept of interest, then scroll down to the **Comments** section (as shown in the screenshot below) and post your feedback directly there.

  ![VocView Comments Section](imgs/vocview_comments.jpg)

* **Missing concepts**  
  If you believe a soil‑health concept is missing from the SHKG, please open a new [GitHub issue](https://github.com/soilwise-he/soil-health-knowledge-graph/issues) to let us know.

---

## 📝 How to Cite

```bibtex
@inproceedings{wang2025soil,
  author    = {Beichen Wang and Luís Moreira de Sousa and Anna Fensel},
  title     = {Make soil healthy again: Construction of ontology-compliant soil health knowledge graph with large language models},
  booktitle = {Proceedings of the 13th Knowledge Capture Conference 2025},
  year      = {2025},
  doi       = {10.1145/3731443.3771730}
}
```

---

## 🙏 Acknowledgements

This work was supported by the EU's Horizon Europe research and innovation programme within the [SoilWise](https://cordis.europa.eu/project/id/101112838) project (grant agreement ID: 101112838).

## 📝 To-do

See [Issues](https://github.com/soilwise-he/soil-health-knowledge-graph/issues) for planned tasks and enhancements.

---

## 📄 License

* **Code**: MIT License  [See `LICENSE`](./LICENSE)
* **Data & Ontologies**: CC BY 4.0  (Creative Commons Attribution 4.0 International)

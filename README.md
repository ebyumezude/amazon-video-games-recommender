# Game Shelf · Amazon video game recommender

Pick games you enjoyed, filter by platform and compare recommendations from four models. The Streamlit app searches 1,200 historical Amazon listings across 25 platform categories. Clear your favorites to browse popular games.

**Can a hybrid model beat popularity?** On 1,317 returning reviewers, the hybrid ranked later favorites more than twice as well as popularity by NDCG@10. SVD found the largest share of favorites. Even the best recall was only 8.41%, so most later favorites remained outside the first ten results.

![Star distribution and ranking quality across six approaches](benchmark.png)

## Run locally

Use Python 3.12 from the repository root. The saved catalog and similarity matrices are included. No account, API key or dataset download is needed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest
streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Start with The Last of Us and Uncharted 4, then switch from Hybrid to Text to see how description similarity changes the list. Each explanation highlights one strong connection to a favorite using raw similarity.

For container deployment, build with `docker build -t game-shelf .` and run `docker run --rm -p 8501:8501 game-shelf`. On Streamlit Community Cloud, select the repository, branch `main`, entry point `app.py` and Python 3.12.

## Benchmark

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Hybrid | 1.34% | 8.07% | 0.0478 |
| Truncated SVD | 1.32% | 8.41% | 0.0444 |
| Item cosine | 1.27% | 7.56% | 0.0429 |
| Description TF-IDF | 0.81% | 4.92% | 0.0283 |
| User cosine | 0.75% | 4.24% | 0.0228 |
| Popularity | 0.57% | 3.27% | 0.0199 |

Precision counts the fraction of ten slots with a later positive review. Recall counts the fraction of later positives recovered. NDCG rewards placing hits early. All metrics are averages over reviewers. [Full precision results](model/metrics.csv)

### Data and experiment

1. Join the [Amazon Reviews 2023 five-core ratings](https://amazon-reviews-2023.github.io/data_processing/5core.html) for Video Games to [McAuley Lab product metadata](https://amazon-reviews-2023.github.io/) by parent ASIN. Keep category paths ending in Games with a platform and title. This retains 404,476 of 814,586 reviews. About 62% give five stars.
2. Use ratings of four or five before January 1, 2020 UTC as positive feedback. Select the 1,200 most frequently liked games in that period. Collapse repeats to 177,496 binary interactions from 59,002 reviewers.
3. Compute item cosine from reviewer overlap, cosine on 64-dimensional truncated SVD embeddings and TF-IDF cosine over titles, categories, descriptions and features. Sum similarities to favorites, clip negative scores and divide each method by its profile maximum. Blend item, SVD and text scores with fixed weights of 45%, 30% and 25%.
4. Compare with positive reviewer counts and a cosine-weighted vote from 50 nearest reviewers excluding self. User neighborhoods stay offline to avoid shipping reviewer histories.
5. Require two or more prior liked games and at least one newly reviewed positive in the catalog from 2020 onward. Rank the catalog excluding all previously reviewed items. Break ties by catalog order. The app additionally suppresses zero-score matches.

**Limitations.** The five-core source selects active reviewers and products across the entire period. Product descriptions and category labels are also snapshots and may reflect later edits. This is a retrospective benchmark for returning reviewers. It excludes new releases and treats missing reviews as unknown preferences. Separate editions can appear together. The results do not measure purchase conversion.

## Reproduce the analysis

```sh
pip install -r train-requirements.txt
sh download.sh
python train.py
python plot.py
python -m unittest
```

The downloader checks gzip integrity. Training regenerates the files in [model](model/). Raw ratings and product metadata stay in the ignored data directory. The saved arrays contain only item-to-item similarities.

Data credit goes to Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024, and the UC San Diego McAuley Lab.

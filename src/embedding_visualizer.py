import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


class EmbeddingVisualizer:
    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    NEUTRAL = "#8c8c8c"
    INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

    def __init__(self, model_names, category_names=None):
        self.model_colors = {name: self.SERIES[i] for i, name in enumerate(model_names)}
        self.category_colors = {name: self.SERIES[i] for i, name in enumerate(category_names or [])}

    def _style(self, fig, title, subtitle=None, height=480, legend=True):
        text = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{self.INK_2}'>{subtitle}</span>" if subtitle else "")
        fig.update_layout(
            title=dict(text=text, x=0.01, xanchor="left", font=dict(size=18, color=self.INK)),
            template="plotly_white",
            font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=self.INK),
            height=height,
            margin=dict(l=70, r=30, t=95 if subtitle else 70, b=60),
            showlegend=legend,
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=self.INK_2)),
            hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=self.AXIS),
            bargap=0.25,
            bargroupgap=0.08,
        )
        fig.update_xaxes(showgrid=False, linecolor=self.AXIS, tickfont=dict(color=self.INK_2), title_font=dict(color=self.INK_2))
        fig.update_yaxes(gridcolor=self.GRID, zeroline=False, linecolor=self.AXIS, tickfont=dict(color=self.INK_2), title_font=dict(color=self.INK_2))
        return fig

    def qtype_distribution(self, documents):
        counts = documents["qtype"].value_counts().sort_values()
        fig = go.Figure(go.Bar(
            x=counts.values, y=counts.index, orientation="h", marker=dict(color=self.SERIES[0], cornerradius=4),
            text=counts.values, textposition="outside", textfont=dict(color=self.INK_2),
            hovertemplate="%{y}: %{x:,} Q&A pairs<extra></extra>",
        ))
        fig.update_xaxes(title="Q&A pairs")
        return self._style(fig, "What the knowledge corpus is about", "MedQuAD question types (NIH sources)", 560, False)

    def token_bars(self, words, phrases):
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Top single tokens", "Top learned multi-word phrases"), horizontal_spacing=0.18)
        for col, frame, color in [(1, words, self.SERIES[0]), (2, phrases, self.SERIES[1])]:
            frame = frame.iloc[::-1]
            fig.add_trace(go.Bar(
                x=frame["count"], y=frame["token"], orientation="h", marker=dict(color=color, cornerradius=4),
                hovertemplate="%{y}: %{x:,}<extra></extra>", showlegend=False,
            ), row=1, col=col)
        fig.update_annotations(font=dict(color=self.INK_2, size=14))
        return self._style(fig, "Vocabulary after the normalization pipeline", "Counts after boilerplate removal, lemmatization and phrase detection", 560, False)

    def glove_loss(self, loss_history):
        epochs = np.arange(1, len(loss_history) + 1)
        fig = go.Figure(go.Scatter(
            x=epochs, y=loss_history, mode="lines+markers", line=dict(color=self.SERIES[2], width=2),
            marker=dict(size=8, line=dict(color="white", width=2)),
            hovertemplate="epoch %{x}<br>weighted loss %{y:.4f}<extra></extra>",
        ))
        fig.update_xaxes(title="Epoch")
        fig.update_yaxes(title="Mean weighted squared error")
        return self._style(fig, "GloVe from scratch: training loss", "AdaGrad on the MedQuAD co-occurrence matrix", 420, False)

    def cooccurrence_heatmap(self, glove, words):
        words = [w for w in words if w in glove.word_to_id]
        idx = [glove.word_to_id[w] for w in words]
        dense = glove.cooccurrence.tocsr()[idx][:, idx].toarray()
        fig = go.Figure(go.Heatmap(
            z=np.log1p(dense), x=words, y=words, customdata=dense,
            colorscale=[[0, "#f4f8fe"], [0.35, "#9dc8f7"], [0.7, "#257de0"], [1, "#0e3d7e"]],
            xgap=2, ygap=2, colorbar=dict(title="log(1+X)", tickfont=dict(color=self.INK_2)),
            hovertemplate="%{y} × %{x}<br>weighted count %{customdata:.1f}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(tickangle=-45)
        return self._style(fig, "The raw signal GloVe learns from", "Distance-weighted co-occurrence counts (window = 10) between selected medical terms", 620, False)

    def similarity_strip(self, pair_frame):
        fig = go.Figure()
        models = list(pair_frame["model"].unique())
        for kind, symbol, opacity, color, fill in [
            ("related", "circle", 0.9, self.SERIES[0], "rgba(37,125,224,0.08)"),
            ("unrelated", "x", 0.75, self.SERIES[1], "rgba(244,114,48,0.08)"),
        ]:
            sub = pair_frame[pair_frame["type"] == kind]
            fig.add_trace(go.Box(
                x=sub["model"], y=sub["cosine"], name=f"{kind} pairs", boxpoints="all", jitter=0.5, pointpos=0,
                fillcolor=fill, line=dict(color=color, width=1),
                marker=dict(color=color, size=8, symbol=symbol,
                            opacity=opacity, line=dict(color="white", width=1)),
                customdata=sub["pair"], hovertemplate="%{customdata}<br>cosine %{y:.3f}<extra></extra>",
            ))
        fig.update_layout(boxmode="group")
        fig.update_xaxes(categoryorder="array", categoryarray=models)
        fig.update_yaxes(title="Cosine similarity")
        return self._style(fig, "Do the embeddings separate related from unrelated medical terms?",
                           "30 curated related pairs vs 30 unrelated pairs", 500)

    def projection_grid(self, evaluator, frame, method="tsne", seed=42):
        names = list(evaluator.embeddings)
        cols = 2
        rows = int(np.ceil(len(names) / cols))
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=names, horizontal_spacing=0.06, vertical_spacing=0.1)
        for i, name in enumerate(names):
            X = evaluator.matrix(name, frame["word"])
            if method == "tsne":
                coords = TSNE(n_components=2, perplexity=12, metric="cosine", init="pca", random_state=seed).fit_transform(X)
            else:
                coords = PCA(n_components=2, random_state=seed).fit_transform(X)
            r, c = divmod(i, cols)
            for category, color in self.category_colors.items():
                mask = (frame["category"] == category).to_numpy()
                fig.add_trace(go.Scatter(
                    x=coords[mask, 0], y=coords[mask, 1], mode="markers+text", name=category, legendgroup=category,
                    showlegend=i == 0, text=frame.loc[mask, "word"], textposition="top center",
                    textfont=dict(size=9, color=self.INK_2),
                    marker=dict(color=color, size=9, line=dict(color="white", width=2)),
                    hovertemplate="%{text}<br>" + category + "<extra></extra>",
                ), row=r + 1, col=c + 1)
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
        fig.update_annotations(font=dict(color=self.INK, size=14))
        fig = self._style(fig, "Where medical concepts land in each embedding space",
                          f"{method.upper()} projection of {len(frame)} curated terms, coloured by true category", 460 * rows + 40)
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.03, xanchor="center", x=0.5),
                          margin=dict(b=90))
        return fig

    def dendrogram(self, evaluator, model_name, frame):
        X = evaluator.matrix(model_name, frame["word"])
        fig = ff.create_dendrogram(X, orientation="left", labels=frame["word"].tolist(),
                                   color_threshold=1.1, colorscale=self.SERIES[:5] + self.SERIES[:3],
                                   linkagefun=lambda x: linkage(x, "ward"))
        label_to_category = dict(zip(frame["word"], frame["category"]))
        ticktext = [f"{w}  ·  {label_to_category[w]}" for w in fig.layout.yaxis.ticktext]
        fig.update_yaxes(ticktext=ticktext, tickfont=dict(size=10))
        fig.update_xaxes(title="Ward linkage distance")
        return self._style(fig, f"Hierarchical clustering of medical terms ({model_name})",
                           "Same idea as the Brown-corpus dendrogram in Part 1, but on learned embeddings", 1150, False)

    def grouped_metric_bars(self, frame, metrics, title, subtitle, label_col="model", y_title="Score"):
        fig = go.Figure()
        palette = [self.SERIES[i] for i in range(len(metrics))]
        for metric, color in zip(metrics, palette):
            fig.add_trace(go.Bar(
                x=frame[label_col], y=frame[metric], name=metric, marker=dict(color=color, cornerradius=4),
                text=frame[metric].round(2), textposition="outside", textfont=dict(color=self.INK_2, size=11),
                hovertemplate="%{x}<br>" + metric + ": %{y:.3f}<extra></extra>",
            ))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title=y_title)
        return self._style(fig, title, subtitle, 480)

    def hybrid_sweep(self, sweep):
        fig = go.Figure()
        for name, group in sweep.groupby("model", sort=False):
            fig.add_trace(go.Scatter(
                x=group["dense weight"], y=group["MRR"], mode="lines+markers", name=name,
                line=dict(color=self.model_colors.get(name, self.NEUTRAL), width=2),
                marker=dict(size=8, line=dict(color="white", width=2)),
                hovertemplate=name + "<br>dense weight %{x:.2f}<br>MRR %{y:.3f}<extra></extra>",
            ))
        fig.update_xaxes(title="Weight on the embedding score (0 = pure TF-IDF, 1 = pure embedding)", dtick=0.1)
        fig.update_yaxes(title="Mean reciprocal rank")
        return self._style(fig, "How much should semantic search trust the embeddings?",
                           "MRR on 1,000 held-out MedQuAD questions retrieving their own answer", 480)

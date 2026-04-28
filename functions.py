import numpy as np
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots

COLUMN_LABELS = {
    "dataset": "Dataset",
    "model": "Model",
    "trial": "Trial",
    "learning_rate": "Learning rate",
    "n_estimators": "Number of estimators",
    "test_mse": "Test MSE",
    "fit_time_s": "Fit time",
    "predict_time_s": "Predict time",
    "dataset_label": "Dataset",
    "model_label": "Model",
}

VALUE_LABELS = {
    "BostonHousing": "Boston Housing",
    "Buzzinsocialmedia_Twitter": "Buzz in Social Media — Twitter",
    "Buzzsocialmedia_Twitter": "Buzz in Social Media — Twitter",
    "AdaBoost": "AdaBoost",
    "GradientBoosting": "Gradient Boosting",
    "MyAdaBoostRegressor": "Custom AdaBoost",
    "MyGradientBoostingRegressor": "Custom Gradient Boosting",
}


def nice_name(value):
    return VALUE_LABELS.get(value, COLUMN_LABELS.get(value, str(value)))


# Plot functions

LEGEND_LABELS = {
    "Custom Gradient Boosting": "Custom Gradient<br>Boosting",
    "Custom AdaBoost": "Custom<br>AdaBoost",
}

MODEL_COLORS = {
    "Custom Gradient Boosting": "#636EFA",
    "Custom AdaBoost": "#EF553B",
}

REGRESSION_LINE_COLORS = {
    "Custom Gradient Boosting": "#3F45C9",
    "Custom AdaBoost": "#C43A25",
}


def format_x_value(x):
    if pd.isna(x):
        return None

    if isinstance(x, (int, float, np.integer, np.floating)):
        return f"{x:g}"

    return str(x)


def add_model_legend_column(df):
    df = df.copy()

    if "model_label" not in df.columns:
        if "model" not in df.columns:
            raise KeyError(
                "Brakuje kolumny `model_label` oraz `model`. "
                "Nie da się utworzyć etykiet modeli."
            )

        df["model_label"] = df["model"].map(nice_name)

    df["model_legend"] = df["model_label"].map(lambda x: LEGEND_LABELS.get(x, x))

    return df


def prepare_categorical_parameter_axis(df, par):
    df = df.copy()

    par_plot = f"{par}_plot"

    par_numeric = pd.to_numeric(df[par], errors="coerce")
    par_values = sorted(par_numeric.dropna().unique())
    par_labels = [format_x_value(v) for v in par_values]

    df[par_plot] = par_numeric.map(format_x_value)

    return df, par_plot, par_values, par_labels


def make_boxplot(df_dataset, par_plot, par, metric, dataset_label, par_labels):
    color_map_for_legend = {
        LEGEND_LABELS.get(model_name, model_name): color
        for model_name, color in MODEL_COLORS.items()
    }

    fig = px.box(
        df_dataset,
        x=par_plot,
        y=metric,
        color="model_legend",
        color_discrete_map=color_map_for_legend,
        points="all",
        title=f"{dataset_label}: {nice_name(metric)} vs {nice_name(par)}",
        labels={
            par_plot: nice_name(par),
            metric: nice_name(metric),
            "model_legend": "Model",
            "trial": "Trial",
        },
        hover_data=["trial", "learning_rate", "n_estimators"],
        category_orders={par_plot: par_labels},
    )

    fig.update_traces(
        jitter=1,
        pointpos=0,
        marker=dict(size=6, opacity=0.6),
        selector=dict(type="box"),
    )

    return fig


def compute_linear_regression(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]

    return slope, intercept, r


def add_regression_lines(fig, df_dataset, par, metric, par_values):
    if len(par_values) < 2:
        return fig

    for model_name in df_dataset["model_label"].dropna().unique():
        reg_df = df_dataset.loc[
            df_dataset["model_label"] == model_name, [par, metric]
        ].copy()

        reg_df[par] = pd.to_numeric(reg_df[par], errors="coerce")
        reg_df[metric] = pd.to_numeric(reg_df[metric], errors="coerce")
        reg_df = reg_df.dropna()

        if len(reg_df) < 3:
            continue

        if reg_df[par].nunique() < 2:
            continue

        x_vals = reg_df[par].to_numpy(dtype=float)
        y_vals = reg_df[metric].to_numpy(dtype=float)

        slope, intercept, r = compute_linear_regression(x_vals, y_vals)

        x_line_numeric = np.array(par_values, dtype=float)
        y_line = slope * x_line_numeric + intercept
        x_line_plot = [format_x_value(v) for v in x_line_numeric]

        legend_model_name = LEGEND_LABELS.get(model_name, model_name)

        fig.add_scatter(
            x=x_line_plot,
            y=y_line,
            mode="lines",
            name=f"{legend_model_name}<br>regression<br>r = {r:.3f}",
            line=dict(
                color=REGRESSION_LINE_COLORS.get(model_name, "black"),
                dash="dash",
                width=3,
            ),
            legendgroup=f"regression_{model_name}",
            hovertemplate=(
                f"Model: {model_name}<br>"
                f"{nice_name(par)}: %{{x}}<br>"
                f"Predicted {nice_name(metric)}: %{{y}}<br>"
                f"r = {r:.3f}<extra></extra>"
            ),
        )

    return fig


def style_figure(fig):
    fig.update_layout(
        template="plotly_white",
        width=850,
        height=500,
        title_x=0.5,
        boxmode="group",
        legend_title_text="Legend",
        legend=dict(
            orientation="v",
            x=1.02,
            y=1,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(r=220),
    )

    return fig


def plot_metric_by_parameter(
    df_plot,
    dataset_name,
    par,
    metric,
    show_regression_lines=True,
):
    df_dataset = df_plot.loc[df_plot["dataset"].eq(dataset_name)].copy()

    if df_dataset.empty:
        raise ValueError(f"Brak danych dla datasetu: {dataset_name}")

    dataset_label = nice_name(dataset_name)

    df_dataset = add_model_legend_column(df_dataset)

    df_dataset, par_plot, par_values, par_labels = prepare_categorical_parameter_axis(
        df_dataset, par
    )

    fig = make_boxplot(
        df_dataset=df_dataset,
        par_plot=par_plot,
        par=par,
        metric=metric,
        dataset_label=dataset_label,
        par_labels=par_labels,
    )

    if show_regression_lines:
        fig = add_regression_lines(
            fig=fig,
            df_dataset=df_dataset,
            par=par,
            metric=metric,
            par_values=par_values,
        )

    fig = style_figure(fig)

    return fig


def plot_all_results(
    df_plot,
    pars,
    metrics,
    show_regression_lines=True,
):
    figures = []

    for dataset_name in df_plot["dataset"].dropna().unique():
        for par in pars:
            for metric in metrics:
                if par not in df_plot.columns:
                    print(f"Pomijam: brak kolumny parametru `{par}`")
                    continue

                if metric not in df_plot.columns:
                    print(f"Pomijam: brak kolumny metryki `{metric}`")
                    continue

                fig = plot_metric_by_parameter(
                    df_plot=df_plot,
                    dataset_name=dataset_name,
                    par=par,
                    metric=metric,
                    show_regression_lines=show_regression_lines,
                )

                fig.show()
                figures.append(fig)

    return figures


def plot_dataset_grid(
    df_plot,
    dataset_name,
    pars,
    metrics,
    show_regression_lines=True,
):
    df_dataset = df_plot.loc[df_plot["dataset"].eq(dataset_name)].copy()

    if df_dataset.empty:
        raise ValueError(f"Brak danych dla datasetu: {dataset_name}")

    df_dataset = add_model_legend_column(df_dataset)
    dataset_label = nice_name(dataset_name)

    n_rows = len(metrics)
    n_cols = len(pars)
    subplot_titles = [
        f"{nice_name(metric)} vs {nice_name(par)}" for metric in metrics for par in pars
    ]

    fig_grid = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.10,
    )

    for row, metric in enumerate(metrics, start=1):
        if metric not in df_dataset.columns:
            print(f"Pomijam: brak kolumny metryki `{metric}`")
            continue

        for col, par in enumerate(pars, start=1):
            if par not in df_dataset.columns:
                print(f"Pomijam: brak kolumny parametru `{par}`")
                continue

            cell_df, par_plot, par_values, par_labels = (
                prepare_categorical_parameter_axis(
                    df_dataset,
                    par,
                )
            )

            cell_fig = make_boxplot(
                df_dataset=cell_df,
                par_plot=par_plot,
                par=par,
                metric=metric,
                dataset_label=dataset_label,
                par_labels=par_labels,
            )

            if show_regression_lines:
                cell_fig = add_regression_lines(
                    fig=cell_fig,
                    df_dataset=cell_df,
                    par=par,
                    metric=metric,
                    par_values=par_values,
                )

            for trace in cell_fig.data:
                trace.showlegend = row == 1 and col == 1
                fig_grid.add_trace(trace, row=row, col=col)

            fig_grid.update_xaxes(
                row=row,
                col=col,
                title_text=nice_name(par) if row == n_rows else "",
                categoryorder="array",
                categoryarray=par_labels,
            )

            fig_grid.update_yaxes(
                row=row,
                col=col,
                title_text=nice_name(metric) if col == 1 else "",
            )

    fig_grid.update_layout(
        template="plotly_white",
        width=max(900, 460 * n_cols),
        height=max(600, 300 * n_rows),
        title=f"{dataset_label}: metryki i parametry",
        title_x=0.5,
        boxmode="group",
        legend_title_text="Legend",
        legend=dict(
            orientation="v",
            x=1.02,
            y=1,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(r=220, t=90),
    )

    return fig_grid


def plot_all_results_grid(
    df_plot,
    pars,
    metrics,
    show_regression_lines=True,
):
    figures = []

    for dataset_name in df_plot["dataset"].dropna().unique():
        fig = plot_dataset_grid(
            df_plot=df_plot,
            dataset_name=dataset_name,
            pars=pars,
            metrics=metrics,
            show_regression_lines=show_regression_lines,
        )
        fig.show()
        figures.append(fig)

    return figures

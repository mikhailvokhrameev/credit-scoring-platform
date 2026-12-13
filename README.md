# Credit Scoring Platform

From raw credit data to versioned models you can compare and explain in a browser. This project combines an **end-to-end MLOps pipeline** for Home Credit Default Risk with **Credit Risk Sandbox**, a web service for credit-scoring experiments.

<!-- Screenshot: insert a current Sandbox comparison showing two model versions, their default probabilities, and the explanation for one version. -->

## What the project demonstrates

- **[End-to-end MLOps](mlops/README.md)** — prepare relational data, train and tune four model families, track experiments in MLflow, and gate model promotion on held-out performance and fairness before packaging a release.
- **[Credit Risk Sandbox](apps/credit-risk-sandbox/README.md)** — compare two model versions on the same borrower profile, inspect SHAP explanations, and change inputs to see how default probabilities move. Saved experiments let you revisit the comparison and its settings.

The two parts meet at a versioned release. The web service uses the exact model and fitted preprocessing from the pipeline, so an experiment can be traced back to the model version and its data snapshot.

## Try it locally

From the repository root, with Docker and the Compose plugin running:

```sh
make up
```

Open [Credit Risk Sandbox](http://127.0.0.1:5173). To run a scored comparison on a fresh checkout, follow the [synthetic demo](apps/credit-risk-sandbox/README.md#run-a-scored-demo). It trains and activates two model versions without a Kaggle download. Run `make down` to stop the stack.

For environment settings, troubleshooting, and deployment commands, see the [local development guide](docs/local-development.md).

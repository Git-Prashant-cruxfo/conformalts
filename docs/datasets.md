# Datasets

## Primary research benchmark: ETTh1

ETTh1 is the hourly Electricity Transformer Temperature dataset from the ETDataset project. It is the primary fixed benchmark. ETTh2 is an optional replication, not a required second benchmark. These are transformer-temperature data, not electricity-consumption datasets.

The notebook downloads the public CSV directly from the ETDataset GitHub repository. Check the dataset's access and licence terms before redistributing any copy. The notebook keeps benchmark data in the runtime and does not commit it to this repository.

## User-upload prediction data

Prediction mode accepts a CSV with one timestamp column and one numeric target column. Observations must be regularly spaced. The notebook sorts timestamps, rejects duplicate or off-frequency timestamps, interpolates interior missing values, and asks for an explicit frequency when it cannot infer one. The forecaster predicts only the next observation.

## Source

- ETDataset repository (ETTh1 and ETTh2): https://github.com/zhouhaoyi/ETDataset

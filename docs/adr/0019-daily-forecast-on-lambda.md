# ADR 0019: The daily flood forecast runs on Lambda

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

The model of [ADR 0018](0018-flood-prediction-houston.md) needs a few minutes a day, close to NOAA's
files in us-east-1, and an address where the result for a gauge can be read.

## Decision

| Topic | Decision | Alternatives considered |
|---|---|---|
| Where it runs | Lambda, started by EventBridge Scheduler at 19:15 UTC. NOAA's 12 UTC run is complete at about 18:35 | The spot instance of ADR 0012: minutes of start-up and a possible lack of capacity, for a small job. Airflow: would have to run all day somewhere |
| Reading 720 files of 14 MB | Whole files, 16 at a time, in the region: no transfer cost | Byte ranges: less traffic, more that can go wrong |
| The API | A second function with a public address that reads one published file | API Gateway: rate limits and keys, not needed for public data. The S3 file alone: works too and stays public, but cannot answer for one gauge |
| Packaging | One container image for both | Zip: the libraries are over Lambda's 250 MB |
| Terraform | A configuration and a state of its own, `infra/aws/forecast` | Part of `infra/aws`: a mistake here could then touch the water-mapping jobs |
| The model | Loaded only if its SHA-256 is the tested one's, which is in the configuration | By name: a pickle runs code when it is read |
| Failure | Two more tries, then an alarm by e-mail; a second alarm if no run happened. The API says `stale` 48 h after the issue time | Showing an old forecast as if it were new |

A run that can forecast fewer gauges than it misses counts as failed.

## Cost

Estimated, not measured, at list prices: Lambda and Scheduler inside the free allowance; two alarms
inside the free ten; about 1 GB of images at $0.10 a month; log and file storage in cents. **Under
$1 a month.** The API is public and could be called a great deal: the account's budget alarm is the
guard, and `terraform -chdir=infra/aws/forecast destroy` takes everything down.

## First run

2026-12-30, by hand, of that day's 12 UTC forecast: 44 gauges forecast, 3 left out because they had
too few days to train on (ADDT2, BAKT2, LCTT2). It took 4 min 16 s including the cold start, against
a limit of 15 minutes. The API answered for all and for one gauge.

The job was planned with 4,096 MB; a new AWS account may use 3,008 MB, so it has that. At that size
and time a month of runs is about 23,000 GB-seconds, 6% of the free allowance of 400,000.

## Permissions

Made by the account owner with `infra/aws/grant_forecast_roles.sh`. The daily run may read the model
and the USGS key and write forecasts; the API may read the published forecast; the schedule may start
the daily run. None can do anything else.

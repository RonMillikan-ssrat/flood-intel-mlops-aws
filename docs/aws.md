# Running on AWS

How the cloud parts of this repository are set up on AWS, in order, and who does each step.
Why it is built this way: [ADR 0012](adr/0012-aws.md). What a job does: [phase 7](phases/07-cloud.md)
(written for Google Cloud; the mechanics are the same).

| | Where | Who |
|---|---|---|
| Account, budget alarm, the `floodintel-claude` user and its access key | AWS console | Account owner |
| State bucket, then everything else (`terraform apply`) | Any shell with the user's key | `floodintel-claude` |
| The two IAM roles (`grant_job_roles.sh`, `grant_release_push.sh`) | AWS CloudShell | Account owner |
| A release (`v0.4.0` tag) | GitHub | Repository owner |
| Publish a model, run jobs, the status page | Any shell with the user's key | `floodintel-claude` |

Everything is in `us-east-1`.

## 1. Account (owner, once)

1. A **budget alarm**: Billing → Budgets → Create budget → monthly cost budget, $20, with e-mail
   alerts at 80% (actual) and 100% (forecast).
2. An IAM user **`floodintel-claude`** with the AWS managed policy **PowerUserAccess**
   (everything but IAM) and an access key. Its two values go into the environment that runs the
   commands below (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`), never into the repository.
3. Check: `aws sts get-caller-identity` shows `.../user/floodintel-claude`.

A brand-new account often has a low quota for spot instances. Service Quotas → Amazon EC2 →
"All Standard (A, C, D, H, I, M, R, T, Z) Spot Instance Requests" must be at least 32 (vCPUs)
for the default `m7i.8xlarge`; request an increase there, or use a smaller type
(`-var job_instance_type=m7i.2xlarge` and `--workers 1`).

## 2. Infrastructure (`floodintel-claude`)

The state bucket `floodintel-tfstate-<account>` holds the state of both configurations:
`bootstrap/terraform.tfstate` (the bucket itself) and `floodintel/terraform.tfstate`
(everything else). It already exists in this project's account, so from any fresh copy:

```bash
terraform -chdir=infra/aws/bootstrap init -backend-config=bucket=floodintel-tfstate-<account>
terraform -chdir=infra/aws/bootstrap plan    # "No changes": do not create the bucket again
terraform -chdir=infra/aws init -backend-config=bucket=floodintel-tfstate-<account>
terraform -chdir=infra/aws apply
```

**Only in a new account**, where the bucket does not exist yet, create it first with local
state, then move that state into it:

```bash
printf 'terraform {\n  backend "local" {}\n}\n' > infra/aws/bootstrap/backend_override.tf
terraform -chdir=infra/aws/bootstrap init && terraform -chdir=infra/aws/bootstrap apply
rm infra/aws/bootstrap/backend_override.tf
terraform -chdir=infra/aws/bootstrap init -migrate-state \
  -backend-config=bucket=floodintel-tfstate-<account>
```

`apply` creates, for about nothing a month while no job runs: the data bucket
`floodintel-<account>` (private), the status bucket `floodintel-status-<account>` (public,
read-only), the ECR repository `floodintel/floodintel`, the VPC, the log group and the launch
template. Its outputs name them.

If `apply` fails on the status bucket's policy with "public policies are blocked", the account
has S3 Block Public Access turned on for the whole account: the owner turns off its two "public
bucket policies" settings (S3 → Block Public Access settings for this account), which leaves
every other bucket as it is, since each has its own block.

## 3. IAM roles (owner, once, in CloudShell)

Open CloudShell (the `>_` icon at the top of the console), upload the two scripts from
`infra/aws/` (Actions → Upload file), then:

```bash
bash grant_job_roles.sh        # role floodintel-job for the instances; floodintel-claude may pass it
bash grant_release_push.sh     # role floodintel-release for this repository's release workflow
```

Both can be run again at any time; they print what they set.

## 4. The image (repository owner)

The release workflow pushes the job image to ECR as well as GHCR. Create the release on GitHub
(Releases → Draft a new release → tag `v0.4.0` on `main`). Check: the workflow's run is green,
and the release notes list an `...dkr.ecr.us-east-1.amazonaws.com/floodintel/floodintel:0.4.0`
row with the same digest as GHCR's.

## 5. A model, then jobs (`floodintel-claude`)

```bash
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
NAME=floodintel-resunet-joint2
floodintel cloud publish-model resunet18_joint_round2.pt --name $NAME \
  --to s3://floodintel-$ACCOUNT/models/$NAME
aws s3 cp monitoring/profile-joint2.json s3://floodintel-$ACCOUNT/monitoring/

scripts/aws_job.sh run --from 2026-08-01 --to 2026-09-30
```

`run` prints the job, launches the instance (trying the next zone if one has no spot
capacity), then follows the container's log lines from CloudWatch until the instance writes
`runs/<id>/vm.json` and the run's report, which it prints. Ctrl-C stops following, not the job;
`scripts/aws_job.sh watch <id>` picks it up again. Each instance shuts down, and so terminates,
when its job ends or after 4 hours, whichever is first.

| To see | Where |
|---|---|
| A job's log | CloudWatch → Log groups → `/floodintel/jobs` → the run's stream; the instance's own startup log is `runs/<id>/startup.log` |
| Results | S3 → `floodintel-<account>` → `runs/<id>/` (report, monitoring, `vm.json`) and `maps/` |
| Running instances | EC2 → Instances, filter `tag:app = floodintel` (normally none) |
| Cost | Billing → Cost Explorer, grouped by service |

The report also says how much of the known permanent water each map found and how much dry
land it marked, per scene and pooled, and flags deserts, where marked water is not reliable
([accuracy.md](accuracy.md)). A run over dates that are
already mapped adds the scores to the existing maps without mapping them again.

### Which model runs, and going back to v1

`aws_job.sh` uses `floodintel-resunet-joint2` with its own monitoring profile since 2026-12-26
([ADR 0016](adr/0016-switch-to-joint2.md)); before that, v1. The model file is not in the
repository: it is in the bucket. v1 and its profile stay there too, and so do all its maps. One run
with v1:

```bash
MODEL=s3://floodintel-$ACCOUNT/models/floodintel-unet-vv/1 \
  PROFILE=s3://floodintel-$ACCOUNT/monitoring/profile.json \
  scripts/aws_job.sh run --from 2026-08-17 --to 2026-09-04
```

To go back for good, change `DEFAULT_MODEL` and the default `PROFILE` in `scripts/aws_job.sh`.

### Trying another model next to the current one

A trial run maps dates that are already mapped, with another model. Its maps get their own names
(`maps/<scene>/water_<name>.tif`), so the current model's stay as they are, and the next ordinary
run uses the current model again. Publish the model under a name of its own as above, build its
profile (`floodintel monitor profile`), and set `MODEL`, `PROFILE` and **`STATUS=`** (empty) for the
run. Without `STATUS=` the public status page, and the pictures it offers to Ron's site, would show
the trial's maps.

## The status page

Every `aws_job.sh run` passes `--status s3://floodintel-status-<account>` (set `STATUS=` to
skip it), so after each run the public bucket holds:

| File | What |
|---|---|
| `status.json` | Model (version, validation IoU, alias), last run (scenes, mapped, refused, failed, duration, monitoring status and findings), the newest mapped scenes with their accuracy scores and desert flag, the last 30 runs |
| `thumbs/<scene>.png` | Each listed scene's water map, 480 px: blue water, beige ground, transparent outside the scene |
| `pictures/<scene>-radar.webp`, `-water.webp` | The newest 3 scenes, up to 1200 px, north-up: the radar image, and the same with the model's water in blue. Made from ICEYE open data (CC BY 4.0: credit it where you show them) |
| `widget.js`, `widget.css` | Draw `status.json` into a page |
| `widget.html` | An example page: `https://floodintel-status-<account>.s3.amazonaws.com/widget.html` |

To show it on your own site, add to any page:

```html
<link rel="stylesheet" href="https://floodintel-status-ACCOUNT.s3.amazonaws.com/widget.css">
<div id="floodintel-status"></div>
<script src="https://floodintel-status-ACCOUNT.s3.amazonaws.com/widget.js" defer></script>
```

The widget follows the page's text colour and font size; any `--fi-*` variable in
`widget.css` can be overridden on `#floodintel-status`. `data-history="0"` on the div hides
the table of recent runs. Files are cached for 5 minutes, so a new run shows up within that.

Ron's own site ([ronsite](https://github.com/RonMillikan-ssrat/ronsite)) shows the pictures too: a
scheduled workflow there reads `status.json` and opens a pull request with the pictures when a
run has new ones. Nothing here needs access to that repository.

To publish the page for a run again (or for a run made before `--status` existed):

```bash
floodintel status publish s3://floodintel-$ACCOUNT/runs/<id> --to s3://floodintel-status-$ACCOUNT
```

## The daily flood forecast

Why it is built this way, and its cost: [ADR 0019](adr/0019-daily-forecast-on-lambda.md).

**The owner, once, in CloudShell** (upload `infra/aws/grant_forecast_roles.sh` first). The second
command asks for the USGS key without showing it:

```bash
bash grant_forecast_roles.sh
read -rsp "USGS key: " K && aws ssm put-parameter --region us-east-1 \
  --name /floodintel/usgs-api-key --type SecureString --value "$K" --overwrite; unset K
```

**Then, with `floodintel-claude`'s key, docker and terraform:**

```bash
scripts/forecast_deploy.sh model
scripts/forecast_deploy.sh image
ALARM_EMAIL=you@example.com scripts/forecast_deploy.sh plan
ALARM_EMAIL=you@example.com scripts/forecast_deploy.sh apply
scripts/forecast_deploy.sh run
curl -s "$(scripts/forecast_deploy.sh url)gauges/BOLT2"
```

Confirm the e-mail from AWS, or the alarms reach nobody. A new version is `image`, then `apply`.

**The map page:** `scripts/forecast_deploy.sh map` publishes `prediction/map/` next to the forecast and
prints the address. The page reads `latest.json` whenever it is opened, so it follows the daily run by
itself and is published again only when the page changes. It loads Leaflet from unpkg (checked by
hash) and the base map from USGS.

## Taking it down

`terraform -chdir=infra/aws destroy` removes everything but the data bucket while it holds
objects (on purpose; empty it first to remove it too). The roles go with
`aws iam delete-role-policy` / `delete-role` in CloudShell. The state bucket goes last, by hand
in the S3 console (Empty, then Delete): it holds its own state, so
`terraform -chdir=infra/aws/bootstrap destroy` cannot remove it.

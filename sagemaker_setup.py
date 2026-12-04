"""
Task 1.2 of the brief: set up a SageMaker notebook instance and give it access to an S3 bucket.

What it does (all with boto3, using your own AWS credentials / `aws configure`):
  setup   create an S3 bucket, an IAM role that can read/write only that bucket, a lifecycle script
          (installs Tesseract, PyTesseract, OpenCV, YOLOv3) and a notebook instance
  upload  copy the dataset folder (and optionally the model folder) to the bucket
  delete  stop and delete the notebook instance (so it stops costing money)

Usage:
    pip install boto3
    python aws/sagemaker_setup.py setup  --bucket my-ocr-bucket-12345 --region ap-south-1
    python aws/sagemaker_setup.py upload --bucket my-ocr-bucket-12345 --path datasets/lab_reports --prefix datasets/lab_reports
    python aws/sagemaker_setup.py delete

Then open the notebook instance in the SageMaker console, upload the project files and run
OCR_YOLOv3_Tesseract_Colab.ipynb (replace the Drive paths by /home/ec2-user/SageMaker/... or by S3 downloads).

COST: unlike Colab, AWS is not free. ml.t3.medium (CPU) is cheap but too slow for YOLOv3 training;
ml.g4dn.xlarge (GPU) costs roughly 0.7 USD per hour. Run `delete` when you are done.

This script was written against the boto3 API but has NOT been run (no AWS account was available
while building the project). Check it with a throw-away bucket first.
"""
import argparse
import base64
import json
import os
import sys
import time

import boto3
from botocore.exceptions import ClientError

NAME = "ocr-yolo-tesseract"
ROLE = f"{NAME}-sagemaker-role"
LIFECYCLE = f"{NAME}-install-deps"


def create_bucket(s3, bucket, region):
    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
        print(f"created bucket s3://{bucket}")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("BucketAlreadyOwnedByYou",):
            print(f"bucket s3://{bucket} already exists (yours)")
        else:
            raise
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={k: True for k in (
            "BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")},
    )


def create_role(iam, bucket):
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        print("created role", arn)
    except ClientError as e:
        if e.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
        arn = iam.get_role(RoleName=ROLE)["Role"]["Arn"]
        print("role exists", arn)
    # access to this bucket only (the notebook instance "has access to the S3 bucket")
    policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": f"arn:aws:s3:::{bucket}"},
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
         "Resource": f"arn:aws:s3:::{bucket}/*"}]}
    iam.put_role_policy(RoleName=ROLE, PolicyName=f"{NAME}-s3-access", PolicyDocument=json.dumps(policy))
    time.sleep(10)  # IAM changes take a few seconds to propagate
    return arn


def create_lifecycle(sm):
    script = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "on_start.sh"), "rb").read()
    content = base64.b64encode(script).decode()
    try:
        sm.create_notebook_instance_lifecycle_config(
            NotebookInstanceLifecycleConfigName=LIFECYCLE, OnStart=[{"Content": content}])
        print("created lifecycle config", LIFECYCLE)
    except ClientError as e:
        if "already exist" not in e.response["Error"]["Message"]:
            raise
        sm.update_notebook_instance_lifecycle_config(
            NotebookInstanceLifecycleConfigName=LIFECYCLE, OnStart=[{"Content": content}])
        print("updated lifecycle config", LIFECYCLE)


def setup(a):
    s3 = boto3.client("s3", region_name=a.region)
    iam = boto3.client("iam", region_name=a.region)
    sm = boto3.client("sagemaker", region_name=a.region)
    create_bucket(s3, a.bucket, a.region)
    role_arn = create_role(iam, a.bucket)
    create_lifecycle(sm)
    sm.create_notebook_instance(
        NotebookInstanceName=NAME, InstanceType=a.instance_type, RoleArn=role_arn,
        LifecycleConfigName=LIFECYCLE, VolumeSizeInGB=a.volume_gb)
    print(f"launching notebook instance '{NAME}' ({a.instance_type}); open it from the SageMaker console when InService.")
    print("Remember to run:  python aws/sagemaker_setup.py delete   when you are done (it costs money while running).")


def upload(a):
    s3 = boto3.client("s3", region_name=a.region)
    n = 0
    for root, _, files in os.walk(a.path):
        for f in files:
            full = os.path.join(root, f)
            key = f"{a.prefix.rstrip('/')}/{os.path.relpath(full, a.path)}".replace(os.sep, "/")
            s3.upload_file(full, a.bucket, key)
            n += 1
    print(f"uploaded {n} files to s3://{a.bucket}/{a.prefix}")


def delete(a):
    sm = boto3.client("sagemaker", region_name=a.region)
    try:
        sm.stop_notebook_instance(NotebookInstanceName=NAME)
        sm.get_waiter("notebook_instance_stopped").wait(NotebookInstanceName=NAME)
        sm.delete_notebook_instance(NotebookInstanceName=NAME)
        print("notebook instance deleted")
    except ClientError as e:
        print("could not delete notebook instance:", e.response["Error"]["Message"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "upload", "delete"):
        p = sub.add_parser(name)
        p.add_argument("--region", default=os.environ.get("AWS_REGION", "ap-south-1"))
        if name != "delete":
            p.add_argument("--bucket", required=True)
        if name == "setup":
            p.add_argument("--instance-type", default="ml.t3.medium", help="use ml.g4dn.xlarge for GPU training")
            p.add_argument("--volume-gb", type=int, default=20)
        if name == "upload":
            p.add_argument("--path", required=True)
            p.add_argument("--prefix", required=True)
    a = ap.parse_args()
    {"setup": setup, "upload": upload, "delete": delete}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

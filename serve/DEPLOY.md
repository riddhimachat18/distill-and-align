# Deploy

All commands run from the repo root after `python -m src.export ... --out export/model`.

## Local container
```bash
docker build -f serve/Dockerfile -t distill-align:latest .
docker run --rm -p 8080:8080 --memory 4g distill-align:latest
curl localhost:8080/health
curl -s localhost:8080/agent/run -H 'content-type: application/json' \
  -d '{"query":"What is 17.5% of 2400?","tools":["calculator","get_weather"]}' | python -m json.tool
```
To check arbitrary-UID behaviour (what OpenShift does): add `--user 123456:0` to `docker run`.

## Kubernetes (kind)
```bash
kind create cluster --name da
kind load docker-image distill-align:latest --name da
kubectl apply -f serve/k8s/configmap.yaml -f serve/k8s/deployment.yaml -f serve/k8s/service.yaml
kubectl rollout status deploy/distill-align --timeout=300s
kubectl port-forward svc/distill-align 8080:80 &
curl localhost:8080/health
# optional: kubectl apply -f serve/k8s/hpa.yaml   (needs metrics-server)
```
minikube: `minikube image load distill-align:latest` instead of `kind load`.

## OpenShift (Red Hat Developer Sandbox)
```bash
oc login --token=... --server=...
oc project            # note your namespace

# Route A: binary build in-cluster (uploads your local dir, includes export/model)
oc new-build --binary --strategy=docker --name=distill-align
oc start-build distill-align --from-dir=. --follow

# Route B: push a prebuilt image instead
#   docker tag distill-align:latest quay.io/<user>/distill-align:latest && docker push ...
#   then set image: in serve/openshift/deployment.yaml accordingly

sed -i "s/REPLACE_NAMESPACE/$(oc project -q)/" serve/openshift/deployment.yaml
oc apply -f serve/openshift/configmap.yaml -f serve/openshift/deployment.yaml -f serve/openshift/service.yaml -f serve/openshift/route.yaml
oc get route distill-align
curl https://$(oc get route distill-align -o jsonpath='{.spec.host}')/health
```
If the pod is OOMKilled, check the sandbox memory quota; lower the requests/limits only if the model fits,
otherwise serve a smaller/quantized variant and say so in the README.
Troubleshooting: `Permission denied` => files must be group-0 writable (done in the Dockerfile); HF cache goes to /tmp via HF_HOME.

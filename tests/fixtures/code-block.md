# Deployment Notes

Deployments run from the main branch. Use the script below to deploy manually.

## Manual deployment

```bash
# Build the image first
docker build -t app .
## This line is a comment, not a heading
docker push app
```

The script must be run from the repository root.

~~~python
# A tilde fence works the same way
print("# not a heading either")
~~~

## Rollback

To roll back, deploy the previous image tag.

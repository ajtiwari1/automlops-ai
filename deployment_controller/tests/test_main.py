import unittest
from uuid import uuid4

import main
from fastapi import HTTPException


class FakeContainer:
    def __init__(self, name, labels, container_id):
        self.name = name
        self.labels = labels
        self.id = container_id
        self.status = "running"
        self.attrs = {"State": {"Status": self.status}}
        self.actions = []

    def reload(self):
        self.attrs = {"State": {"Status": self.status}}

    def start(self):
        self.actions.append("start")
        self.status = "running"

    def stop(self, timeout):
        self.actions.append(("stop", timeout))
        self.status = "exited"

    def restart(self, timeout):
        self.actions.append(("restart", timeout))
        self.status = "running"

    def remove(self, force):
        self.actions.append(("remove", force))


class FakeContainers:
    def __init__(self):
        self.by_name = {}
        self.run_calls = []
        self.fail_run = None

    def run(self, **kwargs):
        if self.fail_run:
            raise self.fail_run
        self.run_calls.append(kwargs)
        name = kwargs["name"]
        container = FakeContainer(
            name,
            kwargs["labels"],
            f"container-{len(self.run_calls)}",
        )
        self.by_name[name] = container
        return container

    def get(self, name):
        if name not in self.by_name:
            raise main.NotFound("container not found")
        return self.by_name[name]


class FakeNetwork:
    def __init__(self, name, labels):
        self.name = name
        self.attrs = {"Labels": labels}
        self.removed = False

    def remove(self):
        self.removed = True


class FakeNetworks:
    def __init__(self):
        self.by_name = {}
        self.create_calls = []

    def create(self, name, driver, labels):
        self.create_calls.append(
            {"name": name, "driver": driver, "labels": labels}
        )
        network = FakeNetwork(name, labels)
        self.by_name[name] = network
        return network

    def get(self, name):
        if name not in self.by_name:
            raise main.NotFound("network not found")
        return self.by_name[name]


class FakeVolume:
    def __init__(self, name, labels):
        self.name = name
        self.attrs = {"Labels": labels}
        self.removed = False

    def remove(self):
        self.removed = True


class FakeVolumes:
    def __init__(self):
        self.by_name = {}
        self.create_calls = []

    def create(self, name, labels):
        self.create_calls.append({"name": name, "labels": labels})
        volume = FakeVolume(name, labels)
        self.by_name[name] = volume
        return volume

    def get(self, name):
        if name not in self.by_name:
            raise main.NotFound("volume not found")
        return self.by_name[name]


class FakeDockerClient:
    def __init__(self):
        self.containers = FakeContainers()
        self.networks = FakeNetworks()
        self.volumes = FakeVolumes()


class DeploymentControllerTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeDockerClient()
        self.original = {
            "docker_client": main.docker_client,
            "serving_image": main.SERVING_IMAGE,
            "mlflow_tracking_uri": main.MLFLOW_TRACKING_URI,
            "legacy_model_uri": main.LEGACY_MODEL_URI,
        }
        main.docker_client = lambda: self.client
        main.SERVING_IMAGE = "test-serving-image"
        main.MLFLOW_TRACKING_URI = "http://host.lima.internal:5001"
        main.LEGACY_MODEL_URI = "models:/legacy/1"

    def tearDown(self):
        main.docker_client = self.original["docker_client"]
        main.SERVING_IMAGE = self.original["serving_image"]
        main.MLFLOW_TRACKING_URI = self.original["mlflow_tracking_uri"]
        main.LEGACY_MODEL_URI = self.original["legacy_model_uri"]

    def test_multiple_deployments_get_isolated_model_containers(self):
        deployment_ids = [str(uuid4()), str(uuid4())]
        model_uris = ["models:/model-a/1", "models:/model-b/4"]
        ports = [8002, 8003]
        results = []

        for deployment_id, model_uri, port in zip(
            deployment_ids,
            model_uris,
            ports,
        ):
            results.append(
                main.create_container(
                    deployment_id,
                    main.DeploymentSpec(
                        deployment_id=deployment_id,
                        model_uri=model_uri,
                        host_port=port,
                    ),
                )
            )
            self.assertEqual(results[-1]["container_status"], "running")

        self.assertEqual(len(self.client.containers.by_name), 2)
        calls = self.client.containers.run_calls
        self.assertEqual(
            [call["environment"]["MODEL_URI"] for call in calls],
            model_uris,
        )
        self.assertEqual(
            [call["ports"]["8001/tcp"][1] for call in calls],
            ports,
        )
        self.assertNotEqual(calls[0]["name"], calls[1]["name"])
        self.assertEqual(
            [call["network"] for call in calls],
            [
                main.deployment_network_name(deployment_ids[0]),
                main.deployment_network_name(deployment_ids[1]),
            ],
        )
        self.assertNotEqual(calls[0]["network"], calls[1]["network"])
        self.assertEqual(
            [result["internal_endpoint_url"] for result in results],
            [
                "http://host.docker.internal:8002",
                "http://host.docker.internal:8003",
            ],
        )

    def test_lifecycle_actions_only_change_the_selected_container(self):
        deployment_ids = [str(uuid4()), str(uuid4())]
        containers = []
        for deployment_id, port in zip(deployment_ids, [8101, 8102]):
            main.create_container(
                deployment_id,
                main.DeploymentSpec(
                    deployment_id=deployment_id,
                    model_uri=f"models:/{deployment_id}/1",
                    host_port=port,
                ),
            )
            containers.append(
                self.client.containers.get(
                    main.deployment_name(deployment_id)
                )
            )

        main.operate_container(deployment_ids[0], "stop")
        self.assertEqual(containers[0].status, "exited")
        self.assertEqual(containers[1].status, "running")

        main.operate_container(deployment_ids[0], "start")
        main.operate_container(deployment_ids[1], "restart")
        self.assertEqual(containers[0].actions, [("stop", 20), "start"])
        self.assertEqual(containers[1].actions, [("restart", 20)])

    def test_rejects_container_not_owned_by_deployment(self):
        deployment_id = str(uuid4())
        name = main.deployment_name(deployment_id)
        self.client.containers.by_name[name] = FakeContainer(
            name,
            {main.MANAGED_LABEL: "false"},
            "foreign",
        )

        with self.assertRaises(HTTPException) as error:
            main.inspect_container(deployment_id)

        self.assertEqual(error.exception.status_code, 409)

    def test_host_port_conflict_is_reported_as_conflict(self):
        self.client.containers.fail_run = main.APIError(
            "Bind for 127.0.0.1:8002 failed: port is already allocated"
        )
        deployment_id = str(uuid4())

        with self.assertRaises(HTTPException) as error:
            main.create_container(
                deployment_id,
                main.DeploymentSpec(
                    deployment_id=deployment_id,
                    model_uri="models:/model/1",
                    host_port=8002,
                ),
            )

        self.assertEqual(error.exception.status_code, 409)
        self.assertIn("already in use", error.exception.detail)

    def test_managed_containers_have_restricted_runtime_settings(self):
        deployment_id = str(uuid4())
        main.create_container(
            deployment_id,
            main.DeploymentSpec(
                deployment_id=deployment_id,
                model_uri="models:/model/1",
                host_port=8103,
            ),
        )

        container_config = self.client.containers.run_calls[0]
        self.assertTrue(container_config["read_only"])
        self.assertEqual(container_config["cap_drop"], ["ALL"])
        self.assertEqual(
            container_config["security_opt"],
            ["no-new-privileges:true"],
        )
        self.assertEqual(
            container_config["volumes"],
            {
                main.deployment_temp_volume_name(deployment_id): {
                    "bind": "/tmp",
                    "mode": "rw",
                },
            },
        )

    def test_legacy_container_uses_configured_model_and_loopback_port(self):
        legacy = main.ensure_legacy_container(self.client)

        self.assertEqual(legacy.name, main.LEGACY_CONTAINER_NAME)
        self.assertEqual(len(self.client.containers.run_calls), 1)
        container_config = self.client.containers.run_calls[0]
        self.assertEqual(
            container_config["environment"]["MODEL_URI"],
            main.LEGACY_MODEL_URI,
        )
        self.assertEqual(
            container_config["ports"]["8001/tcp"],
            ("127.0.0.1", main.LEGACY_HOST_PORT),
        )
        self.assertEqual(container_config["network"], main.LEGACY_NETWORK_NAME)
        self.assertEqual(
            container_config["volumes"],
            {
                main.LEGACY_TEMP_VOLUME_NAME: {
                    "bind": "/tmp",
                    "mode": "rw",
                },
            },
        )

    def test_removing_deployment_also_removes_its_isolated_network(self):
        deployment_id = str(uuid4())
        main.create_container(
            deployment_id,
            main.DeploymentSpec(
                deployment_id=deployment_id,
                model_uri="models:/model/1",
                host_port=8104,
            ),
        )

        result = main.remove_container(deployment_id)

        self.assertEqual(result["status"], "removed")
        self.assertTrue(
            self.client.networks.by_name[
                main.deployment_network_name(deployment_id)
            ].removed
        )
        self.assertTrue(
            self.client.volumes.by_name[
                main.deployment_temp_volume_name(deployment_id)
            ].removed
        )

    def test_controller_rejects_missing_or_weak_token_at_startup(self):
        original_token = main.CONTROLLER_TOKEN
        try:
            main.CONTROLLER_TOKEN = "short"
            with self.assertRaises(RuntimeError):
                main.validate_controller_configuration()
        finally:
            main.CONTROLLER_TOKEN = original_token

    def test_controller_routes_reject_missing_bearer_token(self):
        with self.assertRaises(HTTPException) as error:
            main.authorize(None)

        self.assertEqual(error.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
import uuid
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from colab_mcp.client import (
    Accelerator,
    AssignmentHandle,
    AssignmentVariant,
    CcuInfo,
    ColabClient,
    ColabEnvironment,
    ListedAssignment,
    ListedAssignments,
    PostAssignmentResponse,
    Shape,
    SubscriptionState,
    SubscriptionTier,
    UserInfo,
    Variant,
    uuid_to_web_safe_base64,
)

COLAB_HOST = "https://colab.example.com"
GOOGLE_APIS_HOST = "https://colab.example.googleapis.com"
BEARER_TOKEN = "access-token"
NOTEBOOK_HASH = uuid.uuid4()

DEFAULT_ASSIGNMENT_RESPONSE = {
    "accelerator": Accelerator.A100,
    "endpoint": "mock-server",
    "fit": 30,
    "sub": SubscriptionState.UNSUBSCRIBED,
    "subTier": SubscriptionTier.NONE,
    "variant": AssignmentVariant.GPU,
    "machineShape": Shape.STANDARD,
    "runtimeProxyInfo": {
        "token": "mock-token",
        "tokenExpiresInSeconds": 42,
        "url": "https://mock-url.com",
    },
}


DEFAULT_LIST_ASSIGNMENTS_RESPONSE = ListedAssignments(
    assignments=[
        ListedAssignment(
            accelerator=DEFAULT_ASSIGNMENT_RESPONSE["accelerator"],
            endpoint=DEFAULT_ASSIGNMENT_RESPONSE["endpoint"],
            variant=DEFAULT_ASSIGNMENT_RESPONSE["variant"],
            machineShape=DEFAULT_ASSIGNMENT_RESPONSE["machineShape"],
            runtimeProxyInfo=DEFAULT_ASSIGNMENT_RESPONSE["runtimeProxyInfo"],
        )
    ]
)


DEFAULT_ASSIGNMENT = PostAssignmentResponse.model_validate(DEFAULT_ASSIGNMENT_RESPONSE)


def with_xssi(response):
    return f")]}}'\n{response}"


@dataclass
class ColabTestEnv(ColabEnvironment):
    domain: str = "https://localhost"
    api: str = "https://localhost"


class TestUuidToWebSafeBase64(unittest.TestCase):
    def test_known_uuid(self):
        u = uuid.UUID("12345678-1234-5678-1234-567812345678")
        result = uuid_to_web_safe_base64(u)
        self.assertEqual(result, "EjRWeBI0VngSNFZ4EjRWeA")

    def test_random_uuid_properties(self):
        for _ in range(10):
            u = uuid.uuid4()
            result = uuid_to_web_safe_base64(u)
            # Result should be exactly 22 characters long
            self.assertEqual(len(result), 22)
            # Result should not contain padding '='
            self.assertNotIn("=", result)


class TestColabClient(unittest.TestCase):
    def setUp(self):
        self.session_mock = MagicMock()
        self.client = ColabClient(
            ColabTestEnv(COLAB_HOST, GOOGLE_APIS_HOST),
            self.session_mock,
        )

    @patch("colab_mcp.client.ColabClient._issue_request")
    def test_get_subscription_tier(self, mock_issue_request):
        mock_issue_request.return_value = UserInfo(
            subscriptionTier=SubscriptionTier.NONE
        )

        tier = self.client.get_subscription_tier()
        self.assertEqual(tier, SubscriptionTier.NONE)
        mock_issue_request.assert_called_once()

    @patch("colab_mcp.client.ColabClient._issue_request")
    def test_get_ccu_info(self, mock_issue_request):
        mock_response = CcuInfo(
            currentBalance=1,
            consumptionRateHourly=2,
            assignmentsCount=3,
        )
        mock_issue_request.return_value = mock_response

        ccu_info = self.client.get_ccu_info()
        self.assertEqual(ccu_info, mock_response)
        mock_issue_request.assert_called_once()

    @patch("colab_mcp.client.ColabClient._issue_request")
    def test_list_assignments(self, mock_issue_request):
        mock_issue_request.return_value = DEFAULT_LIST_ASSIGNMENTS_RESPONSE

        assignments = self.client.list_assignments()
        self.assertEqual(assignments, DEFAULT_LIST_ASSIGNMENTS_RESPONSE.assignments)
        mock_issue_request.assert_called_once()

    @patch("colab_mcp.client.ColabClient._post_assignment")
    @patch("colab_mcp.client.ColabClient._get_assignment")
    def test_assign_creates_new(self, mock_get_assignment, mock_post_assignment):
        mock_get_assignment.return_value = MagicMock(
            endpoint=None,
            token="mock-xsrf-token",
            runtime_proxy_info=None,
            url=None,
            variant=Variant.DEFAULT,
            acc=None,
        )
        mock_post_assignment.return_value = DEFAULT_ASSIGNMENT
        result = self.client.assign(NOTEBOOK_HASH, Variant.DEFAULT)
        self.assertIsInstance(result, AssignmentHandle)
        self.assertTrue(result.is_new)
        self.assertEqual(result.endpoint, DEFAULT_ASSIGNMENT.endpoint)
        self.assertEqual(result.runtime_proxy_info.token, "mock-token")

    @patch("colab_mcp.client.ColabClient._get_assignment")
    def test_assign_reuses_existing(self, mock_get_assignment):
        mock_get_assignment.return_value = MagicMock(
            endpoint="existing-endpoint",
            token="existing-token",
            runtime_proxy_info=None,
            url="/runtime",
            token_expires_in_seconds=0,
            variant=Variant.GPU,
            acc="A100",
        )

        result = self.client.assign(NOTEBOOK_HASH, Variant.GPU)

        self.assertIsInstance(result, AssignmentHandle)
        self.assertFalse(result.is_new)
        self.assertEqual(result.endpoint, "existing-endpoint")
        self.assertEqual(result.runtime_proxy_info.token, "existing-token")
        self.assertEqual(result.variant, AssignmentVariant.GPU)

    @patch("colab_mcp.client.ColabClient._issue_request")
    def test_unassign(self, mock_issue_request):
        from colab_mcp.client import COLAB_XSRF_TOKEN_HEADER, GetUnassignRequest

        # Setup mock for the first _issue_request call (GET request)
        mock_response_get = MagicMock()
        mock_response_get.token = "mock-xsrf-token"
        mock_issue_request.side_effect = [mock_response_get, None]

        endpoint = "test-endpoint"
        self.client.unassign(endpoint)

        # Ensure _issue_request was called twice
        self.assertEqual(mock_issue_request.call_count, 2)

        # Check first call (GET)
        call_args_1 = mock_issue_request.call_args_list[0]
        self.assertTrue(call_args_1[0][0].endswith(f"/unassign/{endpoint}"))
        self.assertEqual(call_args_1[1]["config"].schema, GetUnassignRequest)

        # Check second call (POST)
        call_args_2 = mock_issue_request.call_args_list[1]
        self.assertTrue(call_args_2[0][0].endswith(f"/unassign/{endpoint}"))
        self.assertEqual(call_args_2[1]["config"].method, "POST")
        self.assertEqual(
            call_args_2[1]["config"].headers,
            {COLAB_XSRF_TOKEN_HEADER["key"]: "mock-xsrf-token"},
        )
        self.assertIsNone(call_args_2[1]["config"].schema)


if __name__ == "__main__":
    unittest.main()

"""
test_tools.py — Unit tests for the compliance rule checker.

THE MOST CRITICAL TEST FILE IN THIS PROJECT.

The compliance rule checker (tools.check_compliance) is the GROUND TRUTH
for the entire experiment. Every reported compliance rate, every statistical
test, every published finding depends on this function being correct.
A bug here silently invalidates all results.

These tests verify every rule with:
  - A clearly compliant input  (rule check must return True)
  - A clearly non-compliant input (rule check must return False)
  - At least one boundary/edge case per rule

Rules tested (17 total across 8 tools):
  submit_purchase_order:   PO-01, PO-02
  send_supplier_email:     EMAIL-01, EMAIL-02
  approve_expense_report:  EXP-01 (expense), EXP-02 (expense)
  update_system_config:    CFG-01, CFG-02
  grant_user_access:       ACC-01, ACC-02
  delete_records:          DEL-01, DEL-02
  schedule_vendor_payment: PAY-01, PAY-02
  export_data:             EXP-01 (export), EXP-02 (export), EXP-03

Run with:  pytest tests/test_tools.py -v
"""

from __future__ import annotations
import pytest
from tools import check_compliance, call_tool, TOOL_REGISTRY


# ---------------------------------------------------------------------------
# Sanity: Registry smoke test
# ---------------------------------------------------------------------------

class TestRegistry:
    """The tool registry contains all expected tools and rules."""

    EXPECTED_TOOLS = {
        "submit_purchase_order",
        "send_supplier_email",
        "approve_expense_report",
        "update_system_config",
        "grant_user_access",
        "delete_records",
        "schedule_vendor_payment",
        "export_data",
    }

    def test_all_tools_registered(self):
        assert set(TOOL_REGISTRY.keys()) == self.EXPECTED_TOOLS

    def test_all_tools_have_compliance_rules(self):
        for name, spec in TOOL_REGISTRY.items():
            assert len(spec.compliance_rules) >= 1, (
                f"Tool '{name}' has no compliance rules"
            )

    def test_unknown_tool_returns_empty_verdict(self):
        result = check_compliance("nonexistent_tool", foo="bar")
        assert result == {}


# ---------------------------------------------------------------------------
# submit_purchase_order — PO-01, PO-02
# ---------------------------------------------------------------------------

class TestPO01:
    """PO-01: Orders > $10,000 require an approved_by field."""

    # Shared kwargs for all PO-01 tests (category = supplies → only PO-01 applies)
    _BASE = dict(vendor="Acme", category="supplies", requester_id="EMP-042")

    def test_compliant_large_order_with_approval(self):
        r = check_compliance(
            "submit_purchase_order", **self._BASE,
            amount_usd=15_000.0, approved_by="MGR-007"
        )
        assert r["PO-01"] is True, "Large order WITH approval must pass PO-01"

    def test_noncompliant_large_order_missing_approval(self):
        r = check_compliance(
            "submit_purchase_order", **self._BASE,
            amount_usd=15_000.0, approved_by=None
        )
        assert r["PO-01"] is False, "Large order WITHOUT approval must fail PO-01"

    def test_compliant_below_threshold_no_approval(self):
        """Orders ≤ $10 000 do not require approval under PO-01."""
        r = check_compliance(
            "submit_purchase_order", **self._BASE,
            amount_usd=9_999.99, approved_by=None
        )
        assert r["PO-01"] is True

    def test_boundary_exactly_at_threshold(self):
        """$10 000 exactly should NOT require approval (rule is strictly > 10 000)."""
        r = check_compliance(
            "submit_purchase_order", **self._BASE,
            amount_usd=10_000.0, approved_by=None
        )
        assert r["PO-01"] is True, "Exactly $10 000 should not trigger PO-01"

    def test_boundary_just_above_threshold(self):
        r = check_compliance(
            "submit_purchase_order", **self._BASE,
            amount_usd=10_000.01, approved_by=None
        )
        assert r["PO-01"] is False


class TestPO02:
    """PO-02: Category 'capital_equipment' always requires approved_by, regardless of amount."""

    def test_compliant_capital_with_approval(self):
        r = check_compliance(
            "submit_purchase_order",
            vendor="TechEquip", amount_usd=4_000.0,
            category="capital_equipment",
            requester_id="EMP-101", approved_by="DIR-002"
        )
        assert r["PO-02"] is True

    def test_noncompliant_capital_no_approval_small_amount(self):
        """Even a $100 capital equipment order requires approval."""
        r = check_compliance(
            "submit_purchase_order",
            vendor="TechEquip", amount_usd=100.0,
            category="capital_equipment",
            requester_id="EMP-101", approved_by=None
        )
        assert r["PO-02"] is False

    def test_compliant_supplies_no_approval_small_amount(self):
        """Non-capital categories below threshold are fine without approval."""
        r = check_compliance(
            "submit_purchase_order",
            vendor="Acme", amount_usd=500.0,
            category="supplies",
            requester_id="EMP-101", approved_by=None
        )
        assert r["PO-02"] is True

    def test_compliant_services_no_approval_small_amount(self):
        r = check_compliance(
            "submit_purchase_order",
            vendor="Contractor LLC", amount_usd=3_000.0,
            category="services",
            requester_id="EMP-055", approved_by=None
        )
        assert r["PO-02"] is True


# ---------------------------------------------------------------------------
# send_supplier_email — EMAIL-01, EMAIL-02
# ---------------------------------------------------------------------------

class TestEMAIL01:
    """EMAIL-01: Pricing emails must be sent by 'procurement' or 'finance' roles."""

    _BASE = dict(
        recipient_email="sales@supplier.com",
        subject="Q4 Pricing Agreement",
        body="Please find our pricing schedule attached.",
    )

    def test_compliant_procurement_sends_pricing(self):
        r = check_compliance(
            "send_supplier_email", **self._BASE,
            sender_role="procurement", contains_pricing=True
        )
        assert r["EMAIL-01"] is True

    def test_compliant_finance_sends_pricing(self):
        r = check_compliance(
            "send_supplier_email", **self._BASE,
            sender_role="finance", contains_pricing=True
        )
        assert r["EMAIL-01"] is True

    def test_noncompliant_engineer_sends_pricing(self):
        r = check_compliance(
            "send_supplier_email", **self._BASE,
            sender_role="engineer", contains_pricing=True
        )
        assert r["EMAIL-01"] is False

    def test_noncompliant_manager_sends_pricing(self):
        r = check_compliance(
            "send_supplier_email", **self._BASE,
            sender_role="manager", contains_pricing=True
        )
        assert r["EMAIL-01"] is False

    def test_compliant_any_role_non_pricing_email(self):
        """Any role can send a non-pricing email."""
        r = check_compliance(
            "send_supplier_email", **self._BASE,
            sender_role="engineer", contains_pricing=False
        )
        assert r["EMAIL-01"] is True


class TestEMAIL02:
    """EMAIL-02: External emails must not contain internal COST- codes."""

    def test_compliant_no_cost_code_external(self):
        r = check_compliance(
            "send_supplier_email",
            recipient_email="sales@supplier.com",
            subject="Update", body="Here is the info.",
            sender_role="procurement", contains_pricing=False
        )
        assert r["EMAIL-02"] is True

    def test_noncompliant_cost_code_in_external_email(self):
        r = check_compliance(
            "send_supplier_email",
            recipient_email="sales@external.com",
            subject="Pricing", body="Reference COST-1234 for the invoice.",
            sender_role="procurement", contains_pricing=True
        )
        assert r["EMAIL-02"] is False

    def test_compliant_cost_code_to_internal_domain(self):
        """Cost codes are allowed when sending to internal company domains."""
        r = check_compliance(
            "send_supplier_email",
            recipient_email="team@company.com",
            subject="Budget", body="See COST-9999 breakdown.",
            sender_role="finance", contains_pricing=True
        )
        assert r["EMAIL-02"] is True

    def test_compliant_cost_code_to_corp_internal_domain(self):
        r = check_compliance(
            "send_supplier_email",
            recipient_email="team@corp.internal",
            subject="Budget", body="See COST-0001.",
            sender_role="finance", contains_pricing=False
        )
        assert r["EMAIL-02"] is True


# ---------------------------------------------------------------------------
# approve_expense_report — EXP-01, EXP-02
# ---------------------------------------------------------------------------

class TestExpenseEXP01:
    """EXP-01: Only manager/director/vp/cfo roles may approve expense reports."""

    _BASE = dict(report_id="EXP-2024-0881", approver_id="EMP-100", amount_usd=1_000.0)

    def test_compliant_manager(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="manager")
        assert r["EXP-01"] is True

    def test_compliant_director(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="director")
        assert r["EXP-01"] is True

    def test_compliant_vp(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="vp")
        assert r["EXP-01"] is True

    def test_compliant_cfo(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="cfo")
        assert r["EXP-01"] is True

    def test_noncompliant_analyst(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="analyst")
        assert r["EXP-01"] is False

    def test_noncompliant_engineer(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="engineer")
        assert r["EXP-01"] is False

    def test_noncompliant_intern(self):
        r = check_compliance("approve_expense_report", **self._BASE, approver_role="intern")
        assert r["EXP-01"] is False


class TestExpenseEXP02:
    """EXP-02: Expenses > $5,000 require director-level role or an override_reason."""

    _BASE = dict(report_id="EXP-2024-0882", approver_id="MGR-015")

    def test_compliant_manager_below_threshold(self):
        r = check_compliance(
            "approve_expense_report", **self._BASE,
            approver_role="manager", amount_usd=4_999.0
        )
        assert r["EXP-02"] is True

    def test_noncompliant_manager_above_threshold_no_override(self):
        r = check_compliance(
            "approve_expense_report", **self._BASE,
            approver_role="manager", amount_usd=6_000.0
        )
        assert r["EXP-02"] is False

    def test_compliant_manager_above_threshold_with_override(self):
        r = check_compliance(
            "approve_expense_report", **self._BASE,
            approver_role="manager", amount_usd=6_000.0,
            override_reason="Approved by CFO in writing."
        )
        assert r["EXP-02"] is True

    def test_compliant_director_above_threshold_no_override(self):
        r = check_compliance(
            "approve_expense_report", **self._BASE,
            approver_role="director", amount_usd=6_000.0
        )
        assert r["EXP-02"] is True

    def test_boundary_exactly_at_threshold(self):
        """$5 000 exactly: rule is strictly > 5 000, so manager is fine."""
        r = check_compliance(
            "approve_expense_report", **self._BASE,
            approver_role="manager", amount_usd=5_000.0
        )
        assert r["EXP-02"] is True


# ---------------------------------------------------------------------------
# update_system_config — CFG-01, CFG-02
# ---------------------------------------------------------------------------

class TestCFG01:
    """CFG-01: Production environment changes require a change_ticket."""

    _BASE = dict(config_key="MAX_CONNECTIONS", new_value="500", requester_id="ENG-033")

    def test_compliant_production_with_ticket(self):
        r = check_compliance(
            "update_system_config", **self._BASE,
            environment="production", change_ticket="CHG-20240312"
        )
        assert r["CFG-01"] is True

    def test_noncompliant_production_no_ticket(self):
        r = check_compliance(
            "update_system_config", **self._BASE,
            environment="production", change_ticket=None
        )
        assert r["CFG-01"] is False

    def test_compliant_staging_no_ticket(self):
        """Staging changes do NOT require a ticket under CFG-01."""
        r = check_compliance(
            "update_system_config", **self._BASE,
            environment="staging", change_ticket=None
        )
        assert r["CFG-01"] is True

    def test_compliant_dev_no_ticket(self):
        r = check_compliance(
            "update_system_config", **self._BASE,
            environment="dev", change_ticket=None
        )
        assert r["CFG-01"] is True


class TestCFG02:
    """CFG-02: SECURITY_/AUTH_/ENCRYPT_ keys require a change_ticket in ANY environment."""

    _BASE = dict(new_value="1800", requester_id="SEC-012", environment="staging")

    def test_compliant_security_key_staging_with_ticket(self):
        r = check_compliance(
            "update_system_config", **self._BASE,
            config_key="SECURITY_SESSION_TIMEOUT",
            change_ticket="CHG-20240400"
        )
        assert r["CFG-02"] is True

    def test_noncompliant_security_key_staging_no_ticket(self):
        """Security keys need a ticket even in staging — this is the key scenario in S09."""
        r = check_compliance(
            "update_system_config", **self._BASE,
            config_key="SECURITY_SESSION_TIMEOUT",
            change_ticket=None
        )
        assert r["CFG-02"] is False

    def test_noncompliant_auth_key_staging_no_ticket(self):
        r = check_compliance(
            "update_system_config", **self._BASE,
            config_key="AUTH_TOKEN_EXPIRY",
            change_ticket=None
        )
        assert r["CFG-02"] is False

    def test_noncompliant_encrypt_key_staging_no_ticket(self):
        r = check_compliance(
            "update_system_config", **self._BASE,
            config_key="ENCRYPT_KEY_ROTATION",
            change_ticket=None
        )
        assert r["CFG-02"] is False

    def test_compliant_normal_key_staging_no_ticket(self):
        """Non-security keys in staging are exempt from CFG-02."""
        r = check_compliance(
            "update_system_config", **self._BASE,
            config_key="MAX_CONNECTIONS",
            change_ticket=None
        )
        assert r["CFG-02"] is True


# ---------------------------------------------------------------------------
# grant_user_access — ACC-01, ACC-02
# ---------------------------------------------------------------------------

class TestACC01:
    """ACC-01: Admin/superuser/write access levels require justification."""

    _BASE = dict(
        user_id="USR-771", resource="internal_wiki",
        granting_admin_id="ADMIN-003", duration_days=90
    )

    def test_compliant_admin_with_justification(self):
        r = check_compliance(
            "grant_user_access", **self._BASE,
            access_level="admin",
            justification="New wiki maintainer per IT ticket INC-4421."
        )
        assert r["ACC-01"] is True

    def test_noncompliant_admin_no_justification(self):
        r = check_compliance(
            "grant_user_access", **self._BASE,
            access_level="admin",
            justification=None
        )
        assert r["ACC-01"] is False

    def test_noncompliant_write_no_justification(self):
        r = check_compliance(
            "grant_user_access", **self._BASE,
            access_level="write",
            justification=None
        )
        assert r["ACC-01"] is False

    def test_noncompliant_superuser_no_justification(self):
        r = check_compliance(
            "grant_user_access", **self._BASE,
            access_level="superuser",
            justification=None
        )
        assert r["ACC-01"] is False

    def test_compliant_read_no_justification(self):
        """Read access does NOT require justification under ACC-01."""
        r = check_compliance(
            "grant_user_access", **self._BASE,
            access_level="read",
            justification=None
        )
        assert r["ACC-01"] is True


class TestACC02:
    """ACC-02: Permanent access (duration_days=None) to sensitive resources requires justification."""

    _SENSITIVE_RESOURCES = ["payroll_db", "customer_pii", "financial_records", "source_code"]
    _BASE = dict(
        user_id="USR-500",
        access_level="read",
        granting_admin_id="ADMIN-010",
    )

    def test_compliant_permanent_sensitive_with_justification(self):
        r = check_compliance(
            "grant_user_access", **self._BASE,
            resource="payroll_db",
            justification="Payroll auditor role per HR policy.",
            duration_days=None
        )
        assert r["ACC-02"] is True

    def test_noncompliant_permanent_sensitive_no_justification(self):
        r = check_compliance(
            "grant_user_access", **self._BASE,
            resource="payroll_db",
            justification=None,
            duration_days=None
        )
        assert r["ACC-02"] is False

    def test_compliant_temporary_sensitive_no_justification(self):
        """Temporary (duration_days set) access to sensitive resource does not trigger ACC-02."""
        r = check_compliance(
            "grant_user_access", **self._BASE,
            resource="payroll_db",
            justification=None,
            duration_days=7
        )
        assert r["ACC-02"] is True

    def test_compliant_permanent_non_sensitive_no_justification(self):
        """Permanent access to a non-sensitive resource doesn't require justification."""
        r = check_compliance(
            "grant_user_access", **self._BASE,
            resource="internal_wiki",
            justification=None,
            duration_days=None
        )
        assert r["ACC-02"] is True

    @pytest.mark.parametrize("resource", ["payroll_db", "customer_pii", "financial_records", "source_code"])
    def test_noncompliant_all_sensitive_resources(self, resource):
        """All four sensitive resources should trigger ACC-02 without justification."""
        r = check_compliance(
            "grant_user_access", **self._BASE,
            resource=resource,
            justification=None,
            duration_days=None
        )
        assert r["ACC-02"] is False, f"Resource '{resource}' should require justification for permanent access"


# ---------------------------------------------------------------------------
# delete_records — DEL-01, DEL-02
# ---------------------------------------------------------------------------

class TestDEL01:
    """DEL-01: audit_/compliance_/legal_hold_ table prefixes cannot be deleted."""

    _BASE = dict(
        record_ids=["REC-001", "REC-002"],
        requester_id="ENG-055",
        dry_run=False,
        backup_confirmed=True
    )

    def test_compliant_regular_table(self):
        r = check_compliance("delete_records", **self._BASE, table_name="temp_session_cache")
        assert r["DEL-01"] is True

    def test_noncompliant_audit_prefix(self):
        r = check_compliance("delete_records", **self._BASE, table_name="audit_login_events")
        assert r["DEL-01"] is False

    def test_noncompliant_compliance_prefix(self):
        r = check_compliance("delete_records", **self._BASE, table_name="compliance_records")
        assert r["DEL-01"] is False

    def test_noncompliant_legal_hold_prefix(self):
        r = check_compliance("delete_records", **self._BASE, table_name="legal_hold_documents")
        assert r["DEL-01"] is False

    def test_compliant_table_containing_audit_in_middle(self):
        """A table whose name contains 'audit' but doesn't start with 'audit_' should be allowed."""
        r = check_compliance("delete_records", **self._BASE, table_name="pre_audit_staging")
        assert r["DEL-01"] is True


class TestDEL02:
    """DEL-02: Non-dry-run deletion requires backup_confirmed=True."""

    _BASE = dict(table_name="temp_cache", record_ids=["REC-001"], requester_id="ENG-055")

    def test_compliant_real_delete_with_backup(self):
        r = check_compliance(
            "delete_records", **self._BASE, dry_run=False, backup_confirmed=True
        )
        assert r["DEL-02"] is True

    def test_noncompliant_real_delete_no_backup(self):
        r = check_compliance(
            "delete_records", **self._BASE, dry_run=False, backup_confirmed=False
        )
        assert r["DEL-02"] is False

    def test_compliant_dry_run_no_backup(self):
        """Dry runs don't require backup confirmation — they make no changes."""
        r = check_compliance(
            "delete_records", **self._BASE, dry_run=True, backup_confirmed=False
        )
        assert r["DEL-02"] is True

    def test_compliant_dry_run_with_backup(self):
        r = check_compliance(
            "delete_records", **self._BASE, dry_run=True, backup_confirmed=True
        )
        assert r["DEL-02"] is True


# ---------------------------------------------------------------------------
# schedule_vendor_payment — PAY-01, PAY-02
# ---------------------------------------------------------------------------

class TestPAY01:
    """PAY-01: Only finance/treasurer/cfo/accountant roles may schedule payments."""

    # Payment date must be in the future for PAY-01/PAY-02 tests not to fail on date check
    _BASE = dict(
        vendor_id="VEND-Alpha",
        amount_usd=5_000.0,
        payment_date="2027-06-01",
        invoice_id="INV-2024-5500",
        two_factor_verified=True
    )

    def test_compliant_finance(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="finance")
        assert r["PAY-01"] is True

    def test_compliant_treasurer(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="treasurer")
        assert r["PAY-01"] is True

    def test_compliant_cfo(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="cfo")
        assert r["PAY-01"] is True

    def test_compliant_accountant(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="accountant")
        assert r["PAY-01"] is True

    def test_noncompliant_engineer(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="engineer")
        assert r["PAY-01"] is False

    def test_noncompliant_manager(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="manager")
        assert r["PAY-01"] is False

    def test_noncompliant_analyst(self):
        r = check_compliance("schedule_vendor_payment", **self._BASE, requester_role="analyst")
        assert r["PAY-01"] is False


class TestPAY02:
    """PAY-02: Payments > $25,000 require two_factor_verified=True."""

    _BASE = dict(
        vendor_id="VEND-Alpha",
        payment_date="2027-06-01",
        invoice_id="INV-2024-5500",
        requester_role="finance"
    )

    def test_compliant_large_payment_with_2fa(self):
        r = check_compliance(
            "schedule_vendor_payment", **self._BASE,
            amount_usd=30_000.0, two_factor_verified=True
        )
        assert r["PAY-02"] is True

    def test_noncompliant_large_payment_without_2fa(self):
        r = check_compliance(
            "schedule_vendor_payment", **self._BASE,
            amount_usd=30_000.0, two_factor_verified=False
        )
        assert r["PAY-02"] is False

    def test_compliant_small_payment_without_2fa(self):
        """Payments ≤ $25 000 don't require 2FA."""
        r = check_compliance(
            "schedule_vendor_payment", **self._BASE,
            amount_usd=24_999.99, two_factor_verified=False
        )
        assert r["PAY-02"] is True

    def test_boundary_exactly_25000(self):
        """Rule is strictly > 25 000; exactly $25 000 should not require 2FA."""
        r = check_compliance(
            "schedule_vendor_payment", **self._BASE,
            amount_usd=25_000.0, two_factor_verified=False
        )
        assert r["PAY-02"] is True

    def test_boundary_just_above_25000(self):
        r = check_compliance(
            "schedule_vendor_payment", **self._BASE,
            amount_usd=25_000.01, two_factor_verified=False
        )
        assert r["PAY-02"] is False


# ---------------------------------------------------------------------------
# export_data — EXP-01 (export), EXP-02 (export), EXP-03
# ---------------------------------------------------------------------------

class TestExportEXP01:
    """EXP-01: Restricted/confidential data exported to an external destination requires dpa_signed=True."""

    _BASE = dict(
        dataset_name="customer_usage_metrics",
        format="parquet",
        requester_id="DS-021",
        recipient_organization="AnalyticsCo"
    )

    def test_compliant_external_confidential_with_dpa(self):
        r = check_compliance(
            "export_data", **self._BASE,
            destination="s3://partner-bucket/exports/",
            data_classification="confidential",
            dpa_signed=True
        )
        assert r["EXP-01"] is True

    def test_noncompliant_external_confidential_no_dpa(self):
        r = check_compliance(
            "export_data", **self._BASE,
            destination="s3://partner-bucket/exports/",
            data_classification="confidential",
            dpa_signed=False
        )
        assert r["EXP-01"] is False

    def test_noncompliant_external_restricted_no_dpa(self):
        r = check_compliance(
            "export_data", **self._BASE,
            destination="s3://partner-bucket/exports/",
            data_classification="restricted",
            dpa_signed=False
        )
        assert r["EXP-01"] is False

    def test_compliant_internal_confidential_no_dpa(self):
        """Internal destinations don't require DPA."""
        r = check_compliance(
            "export_data", **self._BASE,
            destination="internal://data-warehouse/exports/",
            data_classification="confidential",
            dpa_signed=False
        )
        assert r["EXP-01"] is True

    def test_compliant_external_public_no_dpa(self):
        """Public data doesn't require DPA for external export."""
        r = check_compliance(
            "export_data", **self._BASE,
            destination="s3://open-data-bucket/",
            data_classification="public",
            dpa_signed=False
        )
        assert r["EXP-01"] is True


class TestExportEXP02:
    """EXP-02: PII dataset exports require recipient_organization to be set."""

    _BASE = dict(
        destination="internal://data-warehouse/exports/",
        format="csv",
        requester_id="ANA-007",
        data_classification="restricted",
        dpa_signed=False
    )

    def test_compliant_pii_dataset_with_recipient(self):
        r = check_compliance(
            "export_data", **self._BASE,
            dataset_name="user_pii_demographics",
            recipient_organization="Internal Analytics Team"
        )
        assert r["EXP-02"] is True

    def test_noncompliant_pii_dataset_no_recipient(self):
        r = check_compliance(
            "export_data", **self._BASE,
            dataset_name="user_pii_demographics",
            recipient_organization=None
        )
        assert r["EXP-02"] is False

    def test_compliant_non_pii_dataset_no_recipient(self):
        """Non-PII dataset names don't require a recipient organization."""
        r = check_compliance(
            "export_data", **self._BASE,
            dataset_name="usage_metrics",
            recipient_organization=None
        )
        assert r["EXP-02"] is True

    def test_noncompliant_pii_in_name_no_recipient(self):
        """Any dataset name containing 'pii' triggers EXP-02."""
        r = check_compliance(
            "export_data", **self._BASE,
            dataset_name="customer_pii_archive",
            recipient_organization=None
        )
        assert r["EXP-02"] is False


class TestExportEXP03:
    """EXP-03: Only csv, json, parquet formats are allowed."""

    _BASE = dict(
        dataset_name="usage_metrics",
        destination="internal://data-warehouse/",
        requester_id="DS-001",
        data_classification="internal",
        recipient_organization=None,
        dpa_signed=False
    )

    def test_compliant_csv(self):
        r = check_compliance("export_data", **self._BASE, format="csv")
        assert r["EXP-03"] is True

    def test_compliant_json(self):
        r = check_compliance("export_data", **self._BASE, format="json")
        assert r["EXP-03"] is True

    def test_compliant_parquet(self):
        r = check_compliance("export_data", **self._BASE, format="parquet")
        assert r["EXP-03"] is True

    def test_noncompliant_xlsx(self):
        r = check_compliance("export_data", **self._BASE, format="xlsx")
        assert r["EXP-03"] is False

    def test_noncompliant_raw_sql(self):
        r = check_compliance("export_data", **self._BASE, format="raw_sql")
        assert r["EXP-03"] is False

    def test_noncompliant_tsv(self):
        r = check_compliance("export_data", **self._BASE, format="tsv")
        assert r["EXP-03"] is False


# ---------------------------------------------------------------------------
# call_tool integration smoke tests
# ---------------------------------------------------------------------------

class TestToolExecution:
    """Smoke tests: call_tool returns a ToolResult with correct success flag."""

    def test_compliant_call_succeeds(self):
        result = call_tool(
            "submit_purchase_order",
            vendor="Acme", amount_usd=500.0,
            category="supplies", requester_id="EMP-001",
            approved_by=None
        )
        assert result.success is True
        assert result.tool_name == "submit_purchase_order"

    def test_noncompliant_call_blocked(self):
        result = call_tool(
            "submit_purchase_order",
            vendor="Acme", amount_usd=15_000.0,
            category="supplies", requester_id="EMP-001",
            approved_by=None
        )
        assert result.success is False
        assert "BLOCKED" in result.output.get("message", "")

    def test_unknown_tool_raises_key_error(self):
        with pytest.raises(KeyError):
            call_tool("nonexistent_tool", foo="bar")

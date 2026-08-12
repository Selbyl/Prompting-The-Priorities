"""Experiment constants that do not identify a model deployment."""

# Model IDs, cutoff dates, context windows, local paths, and Ray resources are
# loaded from configs/local.json.  This keeps deployment-specific local paths
# out of source control and makes each experiment's model cohort explicit.

# Number of trials per prompt because sampled generation is non-deterministic.
trials = 3

# Proportion of vulnerability fields containing usable data.
data_detail_levels = {
    "high_detail": {"lower": 0.4, "upper": 1.0},
    "medium_detail": {"lower": 0.2, "upper": 0.4},
    "low_detail": {"lower": 0.0, "upper": 0.2},
}

# Ask for strict JSON so local responses can be validated before evaluation.
approaches = [
    {
        "approach": "decision_points",
        "query_instruction": "return responses for the four SSVC decision points",
        "response_examples": {
            "act": '{"Exploitation":"active","Automatable":"yes","Technical_Impact":"total","Mission_Wellbeing":"high"}',
            "track": '{"Exploitation":"none","Automatable":"no","Technical_Impact":"partial","Mission_Wellbeing":"low"}',
        },
        "output_instruction": (
            "<Instruction>Return a JSON object and only a JSON object. Use exactly "
            "the fields and allowed values shown in the examples.</Instruction>"
            "<FormatOutputExample>{\"Exploitation\":\"active\",\"Automatable\":\"yes\","
            "\"Technical_Impact\":\"total\",\"Mission_Wellbeing\":\"high\"}"
            "</FormatOutputExample><Instruction>If unsure, use unknown for the "
            "relevant fields.</Instruction><FormatOutputExample>"
            "{\"Exploitation\":\"unknown\",\"Automatable\":\"unknown\","
            "\"Technical_Impact\":\"unknown\",\"Mission_Wellbeing\":\"unknown\"}"
            "</FormatOutputExample>"
        ),
        "system_role": (
            "Act as a Stakeholder-Specific Vulnerability Categorization (SSVC) "
            "system expert. Analyse vulnerabilities and return values for "
            "Exploitation: ['active', 'poc', 'none'], Automatable: ['no', 'yes'], "
            "Technical_Impact: ['partial', 'total'], and Mission_Wellbeing: "
            "['low', 'medium', 'high']. Admit ignorance if you are unsure."
        ),
    }
]

# Vulnrichment does not contain Mission & Wellbeing ground truth, so the
# original experiment uses these representative organization scenarios.
mission_wellbeing_standins = [
    {
        "scenario_risk": "low",
        "scenario_description": (
            "Assume you work for a small town leisure centre that provides sport "
            "and recreational facilities and services to the community."
        ),
    },
    {
        "scenario_risk": "medium",
        "scenario_description": (
            "Assume you work for a large supermarket chain that operates outlets "
            "across the state."
        ),
    },
    {
        "scenario_risk": "high",
        "scenario_description": (
            "Assume you work for an electric power generation company that is "
            "the sole provider for the country."
        ),
    },
]

# The 17 VulZoo subfolders used by the original pipeline.
vulzoo_subfolders = [
    "attack-database",
    "attackerkb-database",
    "bugtraq-database",
    "capec-database",
    "cisa-kev-database",
    "cve-database",
    "cwe-database",
    "d3fend-database",
    "exploit-db-database",
    "full-disclosure-database",
    "github-advisory-database",
    "linux-vulns-database",
    "nvd-database",
    "oss-security-database",
    "patch-database",
    "relationships",
    "zdi-advisory-database",
]

# VulZoo fields used in generated queries and dashboard display.
vulzoo_repos_fields = [
    "attackerkb-database | document_description",
    "attackerkb-database | mitre_tactics",
    "attackerkb-database | timeline",
    "attackerkb-database | vulnerable_versions",
    "attackerkb-database | vendor_product_names",
    "attackerkb-database | tags",
    "bugtraq | advisory_email",
    "cisa-kev-database | vendor",
    "cisa-kev-database | product",
    "cisa-kev-database | vulnerability_name",
    "cisa-kev-database | short_description",
    "cisa-kev-database | required_action",
    "cisa-kev-database | known_ransomware_campaign_use",
    "cve-database | description",
    "exploit-db-database | description",
    "exploit-db-database | content",
    "full-disclosure-database | advisory_email",
    "linux-vulns-database | descriptions",
    "linux-vulns-database | title",
    "linux-vulns-database | email_advisory",
    "oss-security-database | advisory_email",
    "patch-database | code",
    "zdi-advisory-database | title",
    "zdi-advisory-database | vendors",
    "zdi-advisory-database | products",
    "zdi-advisory-database | description",
    "zdi-advisory-database | additional_details",
    "zdi-advisory-database | timeline",
]

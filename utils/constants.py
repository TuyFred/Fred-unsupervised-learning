"""Report-faithful labels, metrics and recommendations from the original work."""

APP_TITLE = "FRED TUYISHIME — UNSUPERVISED MACHINE LEARNING"
APP_TAGLINE = "Discover Patterns. Understand Behaviour. Make Data-Driven Decisions."
AUTHOR_NAME = "Fred Tuyishime"
GITHUB_REPO = "https://github.com/TuyFred/Fred-unsupervised-learning"

NAVY = "#0B1F3A"
NAVY_MID = "#16375F"
STEEL = "#2F5D8C"
LIGHT_GREY = "#F4F6F8"
CARD_BORDER = "#D9E1EA"
WHITE = "#FFFFFF"
TEXT = "#1A2332"
MUTED = "#5B6775"

ISOKO_FEATURES = [
    "Age",
    "MonthlyIncome_RWF",
    "VisitsPerMonth",
    "AvgBasket_RWF",
    "MoMoPayment_Percent",
    "Distance_km",
    "Membership_Months",
]

ISOKO_CLUSTER_NAMES = {
    0: "High-Value Big-Basket Shoppers",
    1: "Young Mobile Money Shoppers",
    2: "Loyal Nearby Frequent Shoppers",
}

ISOKO_CLUSTER_TRAITS = {
    0: "Highest income and by far the largest basket; fewer visits than average; lives furthest from the shop.",
    1: "Largest and youngest group; moderate income, small to medium basket, few visits; newest members; pays mostly by Mobile Money.",
    2: "Very frequent visits but the smallest basket; lives closest; oldest group and longest members; lowest Mobile Money use.",
}

ISOKO_CLUSTER_ACTIONS = {
    0: "Bulk-buy and bundle discounts, a reward for spending above a set amount, and home delivery or Mobile Money cashback on large baskets.",
    1: "Mobile Money payment promotions, loyalty points to bring customers back more often, and low-cost multi-buy offers on everyday items.",
    2: "Loyalty card and member discounts on daily essentials, and 'buy more, save more' offers to raise the basket; do not rely on Mobile Money-only offers.",
}

ISOKO_REPORT = {
    "original_rows": 305,
    "original_columns": 10,
    "unique_customers": 300,
    "duplicates_removed": 5,
    "n_clusters": 3,
    "silhouette": 0.5512,
    "hierarchical_ari": 0.9783,
    "pca_pc1": 45.60,
    "pca_pc2": 42.34,
    "pca_two_components": 87.94,
    "kmeans_random_state": 42,
    "kmeans_n_init": 20,
}

FINANCIAL_FEATURES = [
    "age",
    "log_income",
    "income_sources_count",
    "savings_channels_count",
    "literacy_score",
    "education_rank",
    "products_count",
    "planning_score",
    "has_emergency_fund",
]

FINANCIAL_CLUSTER_NAMES = {
    1: "Unprotected Non-Savers",
    2: "Safety-Net Holders with Narrow Savings",
    3: "Multi-Channel Savers",
    4: "Educated but Under-Using",
}

FINANCIAL_CLUSTER_TRAITS = {
    1: "Largest group. Almost no savings channel (0.5 on average), nobody has an emergency fund, low financial knowledge (literacy 1.7 of 5), 68% had a financial shock.",
    2: "Every person has an emergency fund, but they use few savings channels (0.8) and few formal products. Middle income and middle knowledge.",
    3: "Use many savings channels (2.5 on average, about 3 times more than other groups) but only 18% have an emergency fund and planning habits are the weakest (1.7 of 3).",
    4: "Highest education (2.8) and literacy (2.7 of 5), youngest (32 years), best planning habits (2.0 of 3), but the fewest financial products (1.7) and little savings (0.8 channels).",
}

FINANCIAL_CLUSTER_ACTIONS = {
    1: "Start-small savings campaign: a mobile-money saving wallet with a very small automatic deduction, together with a simple 'build a first emergency fund' message.",
    2: "Move from one safety net to a full protection plan: offer low-cost micro-insurance and pension (for example Ejo Heza) and SACCO term savings.",
    3: "Help them organise what they already do: a budgeting and goal-tracking tool, and a ring-fenced emergency-fund account in a SACCO or bank.",
    4: "Digital offers aimed at educated young adults: bank or SACCO app accounts, mobile insurance and investment-savings products, sold through mobile and online channels.",
}

FINANCIAL_REPORT = {
    "original_rows": 1505,
    "original_columns": 30,
    "respondents": 1500,
    "duplicates_removed": 5,
    "n_features": 9,
    "n_clusters": 4,
    "silhouette": 0.101,
    "davies_bouldin": 2.405,
    "calinski_harabasz": 137.6,
    "stability_ari": 0.627,
    "hierarchical_ari": 0.551,
    "pca_two_components": 25.8,
    "pca_seven_components": 80.9,
    "kmeans_random_state": 42,
    "kmeans_n_init": 50,
}

EDU_MAP = {
    "No formal education": 0,
    "Primary": 1,
    "Secondary": 2,
    "TVET": 3,
    "University": 4,
}

PRODUCT_COLS = [
    "uses_mobile_money",
    "has_bank_account",
    "uses_sacco",
    "uses_mfi",
    "has_insurance",
    "has_pension",
]
PLAN_COLS = ["uses_budget", "tracks_expenses", "has_financial_goal"]
LIT_COLS = [f"literacy_q{i}" for i in range(1, 6)]

EMPLOYMENT_OPTIONS = [
    "Farmer",
    "Other",
    "Piece work",
    "Private/Government employee",
    "Self-employed",
    "Unemployed",
]

EDUCATION_OPTIONS = list(EDU_MAP.keys())
GENDER_OPTIONS = ["Female", "Male"]
DISTRICT_OPTIONS = ["Gasabo", "Kicukiro", "Nyarugenge"]
PROVINCE_OPTIONS = [
    "Eastern Province",
    "Kigali City",
    "Northern Province",
    "Southern Province",
    "Western Province",
    "Unknown",
]
RESIDENCE_OPTIONS = ["Rural", "Urban"]

ISOKO_COLORS = {
    0: "#0B1F3A",
    1: "#2F5D8C",
    2: "#7A8EA3",
}
FINANCIAL_COLORS = {
    1: "#0B1F3A",
    2: "#2F5D8C",
    3: "#4F7EA8",
    4: "#8AA0B5",
}

SYNTHETIC_DISCLOSURE = (
    "This project uses a SIMULATED / SYNTHETIC survey-style dataset. "
    "It was not collected from Rwandan citizens. Results are academic clustering "
    "profiles from that simulated file. They are not official Rwanda national "
    "statistics and they are not actual population estimates."
)

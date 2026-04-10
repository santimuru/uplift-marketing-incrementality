DATASET_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)

TREATMENT_COL = "segment"
OUTCOME_CONVERSION_COL = "conversion"
OUTCOME_SPEND_COL = "spend"

FEATURE_COLS = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
]

TREATMENTS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]

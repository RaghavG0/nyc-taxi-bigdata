-- Q07. Zone-level congestion using the ORIGINAL Task 3 label definition.
-- congestion_level is a percentile of speed WITHIN each zone-hour bucket
-- (bottom 33% = High), so every zone has ~33% "High" trips by construction.
-- Comparing the share of High trips across zones is therefore meaningless;
-- what does differ across zones is the speed at which a trip becomes "High"
-- (the 33rd-percentile boundary of the bucket). This query ranks zones by that
-- boundary, i.e. by how slow traffic has to be before the original label calls
-- it congested, and reports the label share as a sanity check.
WITH bucket AS (
  SELECT
    pickup_zone, pickup_hour,
    COUNT(*)                                                  AS trips,
    MAX(IF(congestion_level = 'High', speed_kmph, NULL))      AS high_congestion_max_speed,
    AVG(speed_kmph)                                           AS avg_speed_kmph,
    COUNTIF(congestion_level = 'High') / COUNT(*)             AS high_share
  FROM `${TRIPS}`
  WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
  GROUP BY pickup_zone, pickup_hour
  HAVING COUNT(*) >= 30          -- skip sparse buckets where percentiles are unstable
)
SELECT
  pickup_zone,
  SUM(trips)                                                  AS zone_trips,
  COUNT(*)                                                    AS hours_covered,
  ROUND(SUM(high_congestion_max_speed * trips) / SUM(trips), 2) AS high_congestion_speed_threshold_kmph,
  ROUND(SUM(avg_speed_kmph * trips) / SUM(trips), 2)          AS avg_speed_kmph,
  ROUND(SUM(high_share * trips) / SUM(trips), 3)              AS high_label_share
FROM bucket
GROUP BY pickup_zone
HAVING SUM(trips) >= 5000
ORDER BY high_congestion_speed_threshold_kmph ASC
LIMIT 20

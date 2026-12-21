-- Q05. Average and median trip duration by pickup zone and time period,
-- for the 15 busiest zones. Periods use the original peak definition
-- (7-10 and 17-20 are peak).
WITH labelled AS (
  SELECT
    pickup_zone, trip_duration, distance_km,
    CASE
      WHEN pickup_hour BETWEEN 0 AND 6   THEN '1_night (0-6)'
      WHEN pickup_hour BETWEEN 7 AND 10  THEN '2_morning_peak (7-10)'
      WHEN pickup_hour BETWEEN 11 AND 16 THEN '3_midday (11-16)'
      WHEN pickup_hour BETWEEN 17 AND 20 THEN '4_evening_peak (17-20)'
      ELSE '5_late_evening (21-23)'
    END AS time_period
  FROM `${TRIPS}`
  WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
),
top_zones AS (
  SELECT pickup_zone FROM labelled GROUP BY pickup_zone ORDER BY COUNT(*) DESC LIMIT 15
)
SELECT
  l.pickup_zone,
  l.time_period,
  COUNT(*)                                            AS trips,
  ROUND(AVG(l.trip_duration), 1)                      AS avg_duration_s,
  APPROX_QUANTILES(l.trip_duration, 100)[OFFSET(50)]  AS median_duration_s,
  ROUND(SUM(l.trip_duration) / SUM(l.distance_km), 1) AS seconds_per_km
FROM labelled l
JOIN top_zones USING (pickup_zone)
GROUP BY l.pickup_zone, l.time_period
ORDER BY l.pickup_zone, l.time_period

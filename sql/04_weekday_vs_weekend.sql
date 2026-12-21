-- Q04. Weekday vs weekend demand by hour: average trips per day of that type.
WITH per_hour AS (
  SELECT day_type, pickup_hour,
         COUNT(*) AS trips,
         COUNT(DISTINCT pickup_date) AS n_days,
         AVG(trip_duration) AS avg_duration_s
  FROM `${TRIPS}`
  WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
  GROUP BY day_type, pickup_hour
)
SELECT
  pickup_hour,
  ROUND(SUM(IF(day_type = 'weekday', trips / n_days, 0)), 1) AS weekday_trips_per_day,
  ROUND(SUM(IF(day_type = 'weekend', trips / n_days, 0)), 1) AS weekend_trips_per_day,
  ROUND(SAFE_DIVIDE(SUM(IF(day_type = 'weekend', trips / n_days, 0)),
                    SUM(IF(day_type = 'weekday', trips / n_days, 0))), 3) AS weekend_to_weekday_ratio,
  ROUND(SUM(IF(day_type = 'weekday', avg_duration_s, 0)), 1) AS weekday_avg_duration_s,
  ROUND(SUM(IF(day_type = 'weekend', avg_duration_s, 0)), 1) AS weekend_avg_duration_s
FROM per_hour
GROUP BY pickup_hour
ORDER BY pickup_hour

-- Q01. Daily trip volume with a 7-day moving average (partition-bounded).
-- Parameters: ${TRIPS}, ${START_DATE}, ${END_DATE}
SELECT
  pickup_date,
  FORMAT_DATE('%A', pickup_date)                     AS day_name,
  COUNT(*)                                           AS trips,
  ROUND(AVG(trip_duration), 1)                       AS avg_duration_s,
  ROUND(AVG(COUNT(*)) OVER (ORDER BY pickup_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 1) AS trips_7d_avg
FROM `${TRIPS}`
WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
GROUP BY pickup_date
ORDER BY pickup_date

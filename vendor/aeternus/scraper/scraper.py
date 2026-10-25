from datetime import datetime, timezone, timedelta
import os
import re
import json
import tls_client
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

class ENTSOEError(Exception):
    pass

class Scraper:
    BASE_URL = "https://transparency.entsoe.eu"
    DATE_FORMAT = "%Y-%m-%dT%H:%M:%S.000Z"
    DEFAULT_AREA = "CTA|10YCH-SWISSGRIDZ"
    DEFAULT_BALANCING_AREA = "LFB|10YCH-SWISSGRIDZ"

    _SESSION_CONFIG = {
        "client_identifier": "chrome_107",
        "ja3_string": (
            "771,4866-4867-4865-49196-49200-49195-49199-52393-52392-49327-49325-"
           "49188-49192-49162-49172-163-159-49315-49311-162-158-49314-49310-107-"
            "106-103-64-57-56-51-50-157-156-52394-49326-49324-49187-49191-49161-"
            "49171-49313-49309-49233-49312-49308-49232-61-192-60-186-53-132-47-65-"
            "49239-49235-49238-49234-196-195-190-189-136-135-69-68-255,"
            "0-11-10-35-16-22-23-49-13-43-45-51-21,29-23-30-25-24,0-1-2"
        ),
        "h2_settings": {
            "HEADER_TABLE_SIZE": 65536,
            "MAX_CONCURRENT_STREAMS": 1000,
            "INITIAL_WINDOW_SIZE": 6291456,
            "MAX_HEADER_LIST_SIZE": 262144,
        },
        "h2_settings_order": [
            "HEADER_TABLE_SIZE",
            "MAX_CONCURRENT_STREAMS",
            "INITIAL_WINDOW_SIZE",
            "MAX_HEADER_LIST_SIZE",
        ],
        "supported_signature_algorithms": [
            "ECDSAWithP256AndSHA256",
            "PSSWithSHA256",
            "PKCS1WithSHA256",
            "ECDSAWithP384AndSHA384",
            "PSSWithSHA384",
            "PKCS1WithSHA384",
            "PSSWithSHA512",
            "PKCS1WithSHA512",
        ],
        "supported_versions": ["GREASE", "1.3", "1.2"],
        "key_share_curves": ["GREASE", "X25519"],
        "cert_compression_algo": "brotli",
        "pseudo_header_order": [":method", ":authority", ":scheme", ":path"],
        "connection_flow": 15663105,
        "header_order": ["accept", "user-agent", "accept-encoding", "accept-language"],
    }

    def __init__(self, timezone: str = "CET", default_area: str = DEFAULT_AREA):
        self.session = tls_client.Session(**self._SESSION_CONFIG)
        self.use_proxy = False
        self.proxies = None # format: {"http": "http://proxy_ip:proxy_port", "https": "http://proxy_ip:proxy_port"}
        self.timezone = timezone
        self.default_area = default_area
        self.headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36",
            "accept": "application/json",
            "content-type": "application/json; charset=utf-8",
            "origin": self.BASE_URL,
            "cookie": "cookieConsent=true; uu.app.bpl=0",
        }
        self.function_map = {
            # BALANCING 
            "GUI_BALANCING_CAPACITY_OUTLOOK": {
                "function": self.balancing_actual_capacities_and_outlook,
                "info": "Actual capacities and outlook"
            },
            # LOAD
            "GUI_TOTAL_LOAD_DAYAHEAD": {
                "function": self.total_load_day_ahead_actual,
                "info": "Total load day ahead actual"
            },
            "GUI_TOTAL_LOAD_WEEKAHEAD": {
                "function": self.total_load_week_ahead,
                "info": "Total load week ahead"
            },
            "GUI_TOTAL_LOAD_MONTHAHEAD": {
                "function": self.total_load_month_ahead,
                "info": "Total load month ahead"
            },
            "GUI_TOTAL_LOAD_YEARAHEAD": {
                "function": self.total_load_year_ahead,
                "info": "Total load year ahead"
            },
            "GUI_LOAD_FORECAST_MARGIN_YEARAHEAD": {
                "function": self.load_forecast_margin_year_ahead,
                "info": "Load forecast margin year ahead"
            },

            # OUTAGES
            "UNAVAILABILITY_IN_TRANSMISSION_GRID": {
                "function": self.outages_unavailability_in_transmission_grid,
                "info": "Outages/unavailability in transmission grid"
            },

            # TRANSMISSION
            "GUI_CONGESTION_COST": {
                "function": self.transmission_cost_of_congestion_management,
                "info": "Transmission cost of congestion management"
            },

            # GENERATION
            "GUI_TOTAL_GENERATION_FORECAST": {
                "function": self.gen_forecast_day_ahead,
                "info": "Generation forecast day ahead"
            },

        }
        if self.use_proxy:
            self.session.proxies = self.proxies

    def _build_payload(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
        **extra,
    ) -> str:
        payload = {
            "dateTimeRange": {
                "from": from_date.strftime(self.DATE_FORMAT),
                "to": to_date.strftime(self.DATE_FORMAT),
            },
            "areaList": area_list if area_list is not None else [self.default_area],
            "timeZone": timezone or self.timezone,
            "sorterList": [],
            "filterMap": {},
            **extra,
        }
        return json.dumps(payload, separators=(",", ":"))
    
    def _post(
        self,
        endpoint: str,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
        action: str = "load",
        **extra,
    ) -> tls_client.response:
        headers = {**self.headers, "referer": f"{self.BASE_URL}/{endpoint}"}
        body = self._build_payload(from_date, to_date, area_list, timezone, **extra)
        response =  self.session.post(
            f"{self.BASE_URL}/{endpoint}/{action}",
            headers=headers,
            data=body
        )
        if "Validation failed." in response.text:
            raise ENTSOEError(f"ENTSO-E error encountered for endpoint '{endpoint}' with action '{action}'. Pls check the parameters and make sure they r valid") 
        return response

    def gen_forecast_day_ahead(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Get generation forecast day ahead data.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of areas to retrieve data for. If None, defaults to the default area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :return: The API response containing the generation forecast day ahead data.
        Note: The maximum date range for this endpoint is ?? (idk pls check urself)
        """
        return self._post("generation/forecast/dayAhead", from_date, to_date, area_list, timezone)

    def transmission_cost_of_congestion_management(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Get transmission cost of congestion management data.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of areas to retrieve data for. If None, defaults to the default area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :return: The API response containing the transmission cost of congestion management data.
        Note: The maximum date range for this endpoint is ?? (idk pls check urself)
        """
        return self._post("transmission/congestionCost", from_date, to_date, area_list, timezone)

    def outages_unavailability_in_transmission_grid(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
        item_index: int = 0,
        page_size: int = 100,
    ) -> tls_client.response:
        """
        Get outages/unavailability in transmission grid data.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of areas to retrieve data for. If None, defaults to the default area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :param item_index: The index of the first item to retrieve (for pagination).
        :param page_size: The number of items to retrieve per page (for pagination).
        :return: The API response containing the outages/unavailability in transmission grid data.
        Note: The maximum date range for this endpoint is ?? (idk pls check urself)"""
        return self._post(
            "outages/productionAndGeneration",
            from_date,
            to_date,
            area_list,
            timezone,
            action="loadOverview",
            intervalPageInfo={"itemIndex": item_index, "pageSize": page_size},
        )

    def total_load_day_ahead_actual(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Max date range is 1 day
        """
        return self._post("load/total/dayAhead", from_date, to_date, area_list, timezone)

    def total_load_week_ahead(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Max date range is 1 week
        """
        return self._post("load/total/weekAhead", from_date, to_date, area_list, timezone)
    
    def total_load_month_ahead(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Get total load month ahead data.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of areas to retrieve data for. If None, defaults to the default area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :return: The API response containing the total load month ahead data.
        Note: The maximum date range for this endpoint is 1 month.
        """
        return self._post("load/total/monthAhead", from_date, to_date, area_list, timezone)
    
    def total_load_year_ahead(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Get total load year ahead data.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of areas to retrieve data for. If None, defaults to the default area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :return: The API response containing the total load year ahead data.
        Note: The maximum date range for this endpoint is 1 year.
        """
        return self._post("load/total/yearAhead", from_date, to_date, area_list, timezone)
    
    def load_forecast_margin_year_ahead(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Get load forecast margin year ahead data.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of areas to retrieve data for. If None, defaults to the default area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :return: The API response containing the load forecast margin year ahead data.
        Note: The maximum date range for this endpoint is 1 year.
        """
        return self._post("load/forecastMargin", from_date, to_date, area_list, timezone)

    def balancing_actual_capacities_and_outlook(
        self,
        from_date: datetime,
        to_date: datetime,
        area_list: list[str] | None = None,
        timezone: str | None = None,
    ) -> tls_client.response:
        """
        Get actual capacities and outlook for balancing.
        :param from_date: The start date for the data retrieval.
        :param to_date: The end date for the data retrieval.
        :param area_list: List of balancing areas to retrieve data for. If None, defaults to the default balancing area.
        :param timezone: The timezone for the data retrieval. If None, defaults to the instance's timezone.
        :return: The API response containing the actual capacities and outlook data.
        Note: The maximum date range for this endpoint is ?? (idk pls check urself)
        """
        areas = area_list if area_list is not None else [self.DEFAULT_BALANCING_AREA]
        return self._post("balancing/capacity/frrRrOutlookAndActual", from_date, to_date, areas, timezone)

    def get_data_function(self, data_type: str):
        """
        Get the function corresponding to the given data type.
        :param data_type: The data type for which to retrieve the function.
        :return: The function corresponding to the data type.
        :raises ValueError: If the data type is not supported.
        """
        if data_type not in self.function_map:
            raise ValueError(f"Data type '{data_type}' is not supported.")
        return self.function_map[data_type]


    @staticmethod
    def _parse_datetime(value: str) -> datetime:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    @staticmethod
    def _get_point_datetime(start: datetime, index: int, resolution: str):
        if resolution.startswith("P") and "M" in resolution and "T" not in resolution:
            months = int(resolution[1:-1]) * index
            month_index = start.month - 1 + months
            year = start.year + month_index // 12
            month = month_index % 12 + 1

            return start.replace(
                year=year,
                month=month,
                day=1
            )

        match = re.fullmatch(
            r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?",
            resolution
        )

        if not match:
            return start

        days, hours, minutes, seconds = (
            int(value or 0) for value in match.groups()
        )

        delta = timedelta(
            days=days,
            hours=hours,
            minutes=minutes,
            seconds=seconds
        )

        return start + delta * index

    @staticmethod
    def _format_excel_sheet_name(name: str) -> str:
        name = re.sub(r'[\\/*?:\[\]]', "_", name)
        return name[:31]

    @staticmethod
    def _excel_safe_value(value):
        if value is None:
            return None

        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)

        if isinstance(value, (str, int, float, bool)):
            return value

        return str(value)
        
    def export_to_excel(
        self,
        response,
        output_path: str = "output.xlsx"
    ):
        """
        Export to excel
        :param response: The API response to export.
        :param output_path: The path to save the Excel file.
        """

        if hasattr(response, "json"):
            data = response.json()
        else:
            data = response

        instances = data.get("instanceList", [])

        if not instances:
            raise ValueError("No instances found in API response.")

        metadata = {
            item["code"]: item["name"]
            for item in data.get("metaData", [])
        }

        wb = Workbook()
        wb.remove(wb.active)

        for instance_index, instance in enumerate(instances):

            curve = instance.get("curveData", {})
            periods = curve.get("periodList", [])

            # order determines the point array order
            attribute_codes = list(
                curve.get(
                    "pointAttributeVariabilityMap", {}
                ).keys()
            )

            for period_index, period in enumerate(periods):

                resolution = period.get("resolution", "")
                points = period.get("pointMap", {})

                interval = period.get("timeInterval", {})
                start = self._parse_datetime(interval["from"])

                headers = ["Date"] + [
                    metadata.get(code, code)
                    for code in attribute_codes
                ]

                sheet_name = self._format_excel_sheet_name(
                    f"Data_{instance_index + 1}_{period_index + 1}"
                )

                ws = wb.create_sheet(sheet_name)
                ws.append(headers)

                # Header styling
                for cell in ws[1]:
                    cell.font = Font(
                        bold=True,
                        color="FFFFFF"
                    )
                    cell.fill = PatternFill(
                        "solid",
                        fgColor="263238"
                    )
                    cell.alignment = Alignment(
                        horizontal="center",
                        vertical="center",
                        wrap_text=True
                    )

                # Process every point
                for point_index, values in sorted(
                    points.items(),
                    key=lambda item: int(item[0])
                ):

                    timestamp = self._get_point_datetime(
                        start,
                        int(point_index),
                        resolution
                    )

                    row = [timestamp.replace(tzinfo=None)]

                    for value in values:
                    
                        value = self._excel_safe_value(value)
                    
                        if value is None:
                            row.append(None)
                            continue
                    
                        try:
                            row.append(float(value))
                        except (ValueError, TypeError):
                            row.append(value)
                            
                    ws.append(row)

                # Format data
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment = Alignment(
                            horizontal="center"
                        )

                        if cell.column == 1:
                            cell.number_format = "DD MMM YYYY HH:MM"
                        elif isinstance(cell.value, (int, float)):
                            cell.number_format = '#,##0.00'

                # Column widths
                for column in ws.columns:
                    letter = get_column_letter(
                        column[0].column
                    )

                    ws.column_dimensions[letter].width = max(
                        18,
                        min(
                            max(
                                len(str(cell.value or ""))
                                for cell in column
                            ) + 3,
                            35
                        )
                    )

                ws.freeze_panes = "B2"
                ws.auto_filter.ref = ws.dimensions
                ws.sheet_view.showGridLines = False

        
        if data.get("metaData"):
            ws = wb.create_sheet("Metadata")

            ws.append([
                "Attribute Code",
                "Name",
                "Data Item Code"
            ])

            for item in data["metaData"]:
                ws.append([
                    item.get("code"),
                    item.get("name"),
                    item.get("dataItemCode")
                ])

            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(
                    "solid",
                    fgColor="263238"
                )

            for column, width in zip("ABC", [35, 35, 50]):
                ws.column_dimensions[column].width = width

            ws.freeze_panes = "A2"
            ws.sheet_view.showGridLines = False

        if not output_path.endswith(".xlsx"):
            output_path += ".xlsx"
        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
        wb.save(output_path)
        return os.path.abspath(output_path)

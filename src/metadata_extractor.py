"""Extract metadata from PDF filenames and content."""

import re
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime


class MetadataExtractor:
    """Extract metadata from DHL shipping label PDFs."""

    # Pattern 1: With two dates DDMMYY format - [STATUS|TMX]-DDMM-DDMMYY-PRODUCT-[ASIN]-Dhl.pdf
    FILENAME_PATTERN_TWO_DATES = re.compile(
        r"^(?P<status>(?:TMX|RETRASADO|PEDIDO|CANCELAD[OA]|CANECLAD[OA])(?:-(?:RETRASADO|PEDIDO|CANCELAD[OA]))*-)??"
        r"(?P<date1>\d{4})-"
        r"(?P<date2>\d{6})-"
        r"(?P<product>[^-]+(?:-[^-]+)*?)"  # Product can have dashes
        r"(?:-(?P<asin>B[0-9A-Z]{9}))?"
        r"-[Dd]hl\.pdf$",
        re.IGNORECASE
    )

    # Pattern 2: With two DDMM dates - [STATUS|TMX]-DDMM-DDMM-PRODUCT-[ASIN]-Dhl.pdf
    FILENAME_PATTERN_TWO_DDMM = re.compile(
        r"^(?P<status>(?:TMX|RETRASADO|PEDIDO|CANCELAD[OA]|CANECLAD[OA])(?:-(?:RETRASADO|PEDIDO|CANCELAD[OA]))*-)??"
        r"(?P<date1>\d{4})-"
        r"(?P<date2>\d{4})-"
        r"(?P<product>[^-]+(?:-[^-]+)*?)"  # Product can have dashes
        r"(?:-(?P<asin>B[0-9A-Z]{9}))?"
        r"-[Dd]hl\.pdf$",
        re.IGNORECASE
    )

    # Pattern 3: Single DDMMYY date - DDMMYY-PRODUCT-[ASIN]-Dhl.pdf
    FILENAME_PATTERN_SINGLE_DDMMYY = re.compile(
        r"^(?P<date1>\d{6})-"
        r"(?P<product>[^-]+(?:-[^-]+)*?)"  # Product can have dashes
        r"(?:-(?P<asin>B[0-9A-Z]{9}))?"
        r"-[Dd]hl\.pdf$",
        re.IGNORECASE
    )

    # Pattern 4: With one DDMM date - [STATUS|TMX]-DDMM-PRODUCT-[ASIN]-Dhl.pdf
    FILENAME_PATTERN_ONE_DATE = re.compile(
        r"^(?P<status>(?:TMX|RETRASADO|PEDIDO|CANCELAD[OA]|CANECLAD[OA])(?:-(?:RETRASADO|PEDIDO|CANCELAD[OA]))*-)??"
        r"(?P<date1>\d{4})-"
        r"(?P<product>[^-]+(?:-[^-]+)*?)"  # Product can have dashes
        r"(?:-(?P<asin>B[0-9A-Z]{9}))?"
        r"-[Dd]hl\.pdf$",
        re.IGNORECASE
    )

    @staticmethod
    def extract_from_filename(filename: str, file_path: Path) -> Dict[str, str]:
        """
        Extract metadata from PDF filename.

        Args:
            filename: PDF filename
            file_path: Full path to the PDF file

        Returns:
            Dictionary with extracted metadata
        """
        metadata = {
            "status": "Done",  # Default status
            "date": "",
            "product_name": "",
            "asin": "",
            "file_path": str(file_path),
            "filename": filename
        }

        # Try to match the filename pattern (try most specific patterns first)
        # Order: DDMM-DDMMYY > DDMM-DDMM > DDMMYY > DDMM
        match = MetadataExtractor.FILENAME_PATTERN_TWO_DATES.match(filename)
        if not match:
            match = MetadataExtractor.FILENAME_PATTERN_TWO_DDMM.match(filename)
        if not match:
            match = MetadataExtractor.FILENAME_PATTERN_SINGLE_DDMMYY.match(filename)
        if not match:
            match = MetadataExtractor.FILENAME_PATTERN_ONE_DATE.match(filename)

        if match:
            groups = match.groupdict()

            # Extract status
            if groups.get("status"):
                # Remove trailing dash if present
                status = groups["status"].rstrip("-")
                metadata["status"] = status
            else:
                # If no status in filename, infer from parent directory
                parent_dir = file_path.parent.name.upper()
                if "DONE" in parent_dir:
                    metadata["status"] = "Done"

            # Extract and parse dates
            # date1 is DDMM (4 digits) - delivery/creation date
            # date2 is DDMMYY (6 digits) - optional shipment date
            date1_str = groups.get("date1", "")
            date2_str = groups.get("date2", "")

            # Prefer date2 (full date) if available, otherwise use date1
            date_str = date2_str if date2_str else date1_str

            if date_str:
                try:
                    # Handle both DDMMYY (6 digits) and DDMM (4 digits)
                    if len(date_str) == 6:
                        day = int(date_str[:2])
                        month = int(date_str[2:4])
                        year = int(date_str[4:6]) + 2000
                    elif len(date_str) == 4:
                        day = int(date_str[:2])
                        month = int(date_str[2:4])
                        year = 2025  # Default to current year
                    else:
                        raise ValueError(f"Unexpected date format: {date_str}")

                    # Create date object
                    date_obj = datetime(year, month, day)
                    metadata["date"] = date_obj.strftime("%Y-%m-%d")
                    metadata["date_raw"] = date_str

                    # Store both dates if available
                    if date1_str:
                        metadata["date1_raw"] = date1_str
                    if date2_str:
                        metadata["date2_raw"] = date2_str

                except (ValueError, TypeError) as e:
                    metadata["date"] = date_str
                    metadata["date_raw"] = date_str

            # Extract product name
            product = groups.get("product", "")
            if product:
                # Clean up product name (remove extra dashes, etc.)
                metadata["product_name"] = product.strip()

            # Extract ASIN (optional)
            asin = groups.get("asin", "")
            if asin:
                metadata["asin"] = asin.strip()
            else:
                metadata["asin"] = ""  # Empty if not present

        # If no match, try to infer status from parent directory
        if metadata["status"] == "Done" and "RETRASADO" not in filename:
            parent_dir = file_path.parent.name.upper()
            if "CANCELADO" in parent_dir:
                metadata["status"] = "CANCELADO"
            elif "PEDIDO" in parent_dir:
                metadata["status"] = "PEDIDO"
            elif "DONE" in parent_dir:
                metadata["status"] = "Done"

        return metadata

    @staticmethod
    def extract_from_content(text: str) -> Dict[str, str]:
        """
        Extract metadata from PDF text content (DHL shipping label).

        Args:
            text: Extracted text from PDF

        Returns:
            Dictionary with extracted metadata
        """
        metadata = {
            "tracking_number": "",
            "recipient": "",
            "address": "",
            "city": "",
            "state": "",
            "zip_code": "",
            "country": "",
            "ship_date": "",
            "weight": "",
            "pieces": ""
        }

        # Extract recipient name (TO: line) - try multiple patterns
        to_match = re.search(r"TO:\s*([^\n]+?)(?:\s+Contact|$)", text, re.MULTILINE | re.IGNORECASE)
        if to_match:
            metadata["recipient"] = to_match.group(1).strip()
        
        # Alternative pattern: "Consignee:" or "Destinatario:"
        if not metadata["recipient"]:
            consignee_match = re.search(r"(?:Consignee|Destinatario):\s*([^\n]+)", text, re.MULTILINE | re.IGNORECASE)
            if consignee_match:
                metadata["recipient"] = consignee_match.group(1).strip()
        
        # Alternative: Look for name patterns after TO: even without Contact
        if not metadata["recipient"]:
            to_simple = re.search(r"TO:\s*([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)+)\b", text, re.MULTILINE)
            if to_simple:
                metadata["recipient"] = to_simple.group(1).strip()
        
        # Mexican DHL format: Name appears after "Mexico" line and before address
        # Pattern: Mexico\n\n<Name>\n\n<Address> OR Mexico\n\n<Name> Contact:
        if not metadata["recipient"]:
            # Look for a name pattern after "Mexico" (1-6 words, allow mixed case, allow initials)
            # The Mexico line may have extra text (e.g. "Mexico LenS")
            # Allow names like: "Esmeralda", "joseph wertman", "JOSE ANGEL BONILLA R", "Elizabeth Moyer ."
            # Name may end with newline or " Contact:"
            mexico_name = re.search(
                r"Mexico[^\n]*\s*\n\s*\n\s*([A-ZÁÉÍÓÚÑa-záéíóúñ][A-ZÁÉÍÓÚÑa-záéíóúñ\s\.]+?)(?:\s*\n\s*\n|\s+Contact:|\n\s*[A-ZÁÉÍÓÚÑ0-9])",
                text,
                re.MULTILINE
            )
            if mexico_name:
                candidate = mexico_name.group(1).strip()
                # Clean up: Remove trailing periods and extra spaces
                candidate = re.sub(r'\s*\.\s*$', '', candidate)
                candidate = ' '.join(candidate.split())

                # Validate: 1-6 words, not too long, not a location/keyword
                words = candidate.split()
                if 1 <= len(words) <= 6 and len(candidate) <= 50:
                    exclude_keywords = ['MEXICO', 'MORELOS', 'GUADALUPE', 'TEMIXCO', 'DESCRIPTION', 'SERVICE', 'ACCOUNT', 'MX', 'ELARES', 'LENS']
                    if not any(kw == word.upper() for word in words for kw in exclude_keywords):
                        # Additional check: not just single letters/initials
                        if not all(len(word) <= 2 for word in words):
                            metadata["recipient"] = candidate

        # Extract address components
        # DHL format: After recipient name, there's usually the street address
        # Look for line after recipient that contains address-like pattern (number + street name)
        # Try multiple patterns:

        # Pattern 1: Traditional Mexican streets (Calle, Avenida, etc.)
        address_match = re.search(
            r"(?:Calle|Avenida|Av\.|Boulevard|Blvd\.|Privada|Priv\.|C\.)\s+([^\n]{10,})",
            text,
            re.IGNORECASE
        )
        if address_match:
            metadata["address"] = address_match.group(0).strip()

        # Pattern 2: Street name + number (most common in DHL labels)
        # Look for pattern: Word(s) followed by number, optionally with "colonia" info
        if not metadata["address"]:
            # Find line after recipient name that looks like an address
            # Pattern: Starts with capital letter(s), contains numbers
            address_pattern = re.search(
                r"\n([A-ZÁÉÍÓÚÑ][^\n]{10,}\d+[^\n]{0,100}?)(?:\n|$)",
                text,
                re.MULTILINE
            )
            if address_pattern:
                addr_candidate = address_pattern.group(1).strip()
                # Exclude if it looks like a city name or other metadata
                if not re.match(r"^\d{5}$", addr_candidate) and "Mexico" not in addr_candidate and "DESCRIPTION" not in addr_candidate:
                    # Clean up: Remove recipient name if it appears at the end
                    # Sometimes OCR captures "Street 123 Name Surname" all in one line
                    if metadata.get("recipient"):
                        recipient_parts = metadata["recipient"].split()
                        # Remove trailing name words if they match recipient
                        for part in recipient_parts:
                            if len(part) > 2:  # Skip short words
                                addr_candidate = re.sub(r'\s+' + re.escape(part) + r'\s*$', '', addr_candidate, flags=re.IGNORECASE)
                    metadata["address"] = addr_candidate.strip()

        # Extract city and state (Mexican locations)
        # DHL format: ZIP_CODE\nCITY , STATE or ZIP_CODE  CITY , STATE
        location_match = re.search(
            r"(\d{5})\s*\n?\s*([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑa-záéíóúñ\s]{2,50}?)\s*,\s*([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑa-záéíóúñ\s]+?)(?:\n|$)",
            text,
            re.MULTILINE
        )
        if location_match:
            metadata["zip_code"] = location_match.group(1).strip()
            # Clean city and state - remove newlines and extra spaces
            city_raw = location_match.group(2).strip()
            state_raw = location_match.group(3).strip()

            # Remove newlines and normalize spaces
            metadata["city"] = ' '.join(city_raw.split())
            # State might have extra text after newline, take only first line/word(s)
            state_clean = state_raw.split('\n')[0].strip()
            # Remove common suffixes like "MX", "MEX"
            state_clean = re.sub(r'\s+(MX|MEX)$', '', state_clean, flags=re.IGNORECASE)
            metadata["state"] = ' '.join(state_clean.split())
            metadata["country"] = "Mexico"

        # Extract ship date
        date_match = re.search(r"Date:\s*(\d{4}[-–]\d{2}[-–]\d{2})", text)
        if date_match:
            metadata["ship_date"] = date_match.group(1).replace("–", "-")

        # Extract weight
        weight_match = re.search(r"Ship\s+Weight:\s*(\d+\.?\d*)\s*grams", text, re.IGNORECASE)
        if weight_match:
            metadata["weight"] = f"{weight_match.group(1)} grams"

        # Extract pieces
        pieces_match = re.search(r"Piece:\s*(\d+\s*/\s*\d+)", text, re.IGNORECASE)
        if pieces_match:
            metadata["pieces"] = pieces_match.group(1).strip()

        # Extract tracking number from barcodes or AWB/EEI lines
        # Normalize common OCR confusions for digits
        def _normalize_candidate(s: str) -> str:
            trans = str.maketrans({
                'O': '0', 'o': '0',
                'I': '1', 'l': '1', '|': '1',
                'S': '5',
                'B': '8',
                'Z': '2',
            })
            s = s.translate(trans)
            return re.sub(r"[^0-9]", "", s)

        # Look for AWB number pattern like: AWB: 6417653141
        awb_match = re.search(r"AWB\s*[:#]?\s*([0-9OolI\-\s]{8,})$", text, re.IGNORECASE | re.MULTILINE)
        if awb_match:
            candidate = _normalize_candidate(awb_match.group(1))
            if len(candidate) >= 10:
                metadata["tracking_number"] = candidate

        # Look for JD line which often contains the tracking at the end
        if not metadata["tracking_number"]:
            jd_match = re.search(r"\bJD\d+\s+\d+\s+(\d{10,12})\b", text, re.IGNORECASE)
            if jd_match:
                metadata["tracking_number"] = jd_match.group(1)

        # EEI line sometimes appears with a date – store separately, don't overwrite tracking
        eei_date_match = re.search(r"EEI\s*:\s*(\d{4}[-–]\d{2}[-–]\d{2})", text, re.IGNORECASE)
        if eei_date_match:
            metadata["eei_date"] = eei_date_match.group(1).replace("–", "-")

        # Fallback: search for any 10–12 digit number tokens
        if not metadata["tracking_number"]:
            candidates = re.findall(r"(?<!\d)(\d{10,12})(?!\d)", text)
            if candidates:
                metadata["tracking_number"] = candidates[-1]

        return metadata

    @staticmethod
    def combine_metadata(
        filename_metadata: Dict[str, str],
        content_metadata: Dict[str, str]
    ) -> Dict[str, str]:
        """
        Combine metadata from filename and content.

        Args:
            filename_metadata: Metadata extracted from filename
            content_metadata: Metadata extracted from PDF content

        Returns:
            Combined metadata dictionary
        """
        combined = filename_metadata.copy()
        combined.update(content_metadata)

        # Always set origin as CAPALSA (fixed origin point for shipments)
        combined["origin"] = "CAPALSA"

        # If recipient was incorrectly captured as CAPALSA (origin), clear it
        if combined.get("recipient") and combined["recipient"].strip().upper().startswith("CAPALSA"):
            combined["recipient"] = ""

        # Create a summary field for better retrieval
        summary_parts = []
        if combined.get("product_name"):
            summary_parts.append(f"Producto: {combined['product_name']}")
        if combined.get("asin"):
            summary_parts.append(f"ASIN: {combined['asin']}")
        if combined.get("status"):
            summary_parts.append(f"Estado: {combined['status']}")
        if combined.get("recipient"):
            summary_parts.append(f"Destinatario: {combined['recipient']}")
        # Include origin explicitly for clarity
        if combined.get("origin"):
            summary_parts.append(f"Origen: {combined['origin']}")
        if combined.get("tracking_number"):
            tn_digits = re.sub(r"\D", "", combined["tracking_number"]) if combined["tracking_number"] else ""
            if len(tn_digits) >= 10:
                summary_parts.append(f"Guía: {combined['tracking_number']}")
        if combined.get("date"):
            summary_parts.append(f"Fecha: {combined['date']}")

        combined["summary"] = " | ".join(summary_parts)

        return combined

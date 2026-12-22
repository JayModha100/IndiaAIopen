# Third-party notices

## Dependencies introduced in Steps 9A–9D

Versions and SPDX expressions below come from the installed distributions. Retain their bundled licence and copyright files when redistributing them.

| Distribution | Upstream and licence | Project use |
| --- | --- | --- |
| [phonenumberslite 9.0.21](https://pypi.org/project/phonenumberslite/9.0.21/) | [David Drysdale and contributors](https://github.com/daviddrysdale/python-phonenumbers), Python port of [Google libphonenumber](https://github.com/google/libphonenumber) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Local detection of phone numbers before external classification |
| [cryptography 51.0.1](https://pypi.org/project/cryptography/51.0.1/) | [PyCA and individual contributors](https://github.com/pyca/cryptography) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) OR [BSD-3-Clause](https://github.com/pyca/cryptography/blob/main/LICENSE.BSD) | [Fernet authenticated encryption](https://cryptography.io/en/latest/fernet/) for evaluator credentials |
| [Alembic 1.20.1](https://pypi.org/project/alembic/1.20.1/) | [Michael Bayer and the Alembic project](https://github.com/sqlalchemy/alembic) · MIT | Revision generation, migration execution and schema comparison |

## Architectural references

The open-source audit brief identified the following design references. These projects are not dependencies of the migration.

- [TelenowAI courier-voice-ai-app](https://github.com/TelenowAI/courier-voice-ai-app) illustrates multilingual follow-up after a failed delivery and customer confirmation before a re-attempt.
- [Fleetbase](https://github.com/fleetbase/fleetbase) illustrates modular logistics operations and shipment lifecycle tracking.
- [Chatwoot](https://github.com/chatwoot/chatwoot) illustrates a shared conversation inbox and handoff to human operators.
- The [Alembic cookbook](https://alembic.sqlalchemy.org/en/latest/cookbook.html) describes adopting existing schemas by stamping a revision and sharing a connection. The [batch migration guide](https://alembic.sqlalchemy.org/en/latest/batch.html) covers SQLite table alterations. The baseline uses the application's own SQLAlchemy metadata and a reviewed revision generated with Alembic.

## Alembic MIT licence

The revision template follows Alembic's generic template. The following notice accompanies the installed distribution.

Copyright 2009-2026 Michael Bayer.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
